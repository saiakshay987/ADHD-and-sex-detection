"""Fold-safety checks for every FITTED transformer.

1. test_fit_never_sees_validation: fit on the fold-0 training rows, transform the fold-0
   validation rows, then change the validation rows' values (and transform them again). The fitted
   parameters must not change, and refitting on the training rows of the perturbed frame must give
   exactly the same parameters (fit depends on the training rows only).
2. test_inside_pipeline_cross_val: each transformer works inside a Pipeline with cross_val_score
   on a tiny synthetic dataset.

Metadata cases use the real train-dev metadata and the real fold 0 (results/folds.csv) when
available; connectome cases use a small synthetic 10-region connectome for the same children.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.calibration import calibrate
from src.config import DATA_DIR, FOLDS_PATH, RAW_FILES
from src.connectome import (MeanEdgeRegressor, NetworkSummary, TangentSpaceTransformer, edge_names,
                            matrix_to_edges)
from src.data import (AGE_COL, NOMINAL_COLS, NUMERIC_COLS, ORDINAL_COLS, SCAN_LOC_COL, SITE_COLUMNS,
                      VALID_CODES, ColumnDropper)
from src.features_meta import AgeNormalizer
from src.harmonize import ConfoundRegressor, FoldSafeComBat
from src.preprocessing import (GroupMedianImputer, OrderedCategoryEncoder, RareLevelGrouper,
                               make_encoder, make_imputer, make_meta_pipeline, make_scaler)
from src.selection import (BorutaSelector, NMFTransformer, PLSTransformer, StabilitySelector, make_ica,
                           make_kbest, make_l1_selector, make_pca, make_variance_threshold)

R_SMALL = 10
N_EDGES = R_SMALL * (R_SMALL - 1) // 2
META_NUM = [c for c in NUMERIC_COLS]


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def _synthetic_edges(ids, seed=0, site=None):
    rng = np.random.default_rng(seed)
    C = np.array([np.corrcoef(rng.normal(size=(R_SMALL, 30))) for _ in ids])
    if site is not None:  # a site effect so harmonisation has something to remove
        C = np.clip(C + 0.05 * np.nan_to_num(np.asarray(site, dtype=float))[:, None, None], -0.99, 0.99)
    r, c = np.triu_indices(R_SMALL, 1)
    return pd.DataFrame(matrix_to_edges(C, r, c), index=ids, columns=edge_names(r, c))


def _synthetic_meta(n=90, seed=1):
    rng = np.random.default_rng(seed)
    ids = pd.Index([f"s{i:03d}" for i in range(n)], name="participant_id")
    X = pd.DataFrame(index=ids)
    for c in NUMERIC_COLS:
        X[c] = rng.normal(10, 3, n).round(1)
    X[AGE_COL] = rng.uniform(6, 17, n)
    for c in NOMINAL_COLS + ORDINAL_COLS:
        codes = VALID_CODES[c]
        X[c] = rng.choice(codes[:4] if c != SCAN_LOC_COL else [1, 2, 3], n).astype(float)
    mask = rng.random(X.shape) < 0.1
    mask[:, list(X.columns).index(SCAN_LOC_COL)] = False
    X = X.mask(mask)
    y = pd.Series((X["SDQ_SDQ_Hyperactivity"].fillna(10) + rng.normal(0, 3, n) > 10).astype(int), index=ids)
    return X, y


@pytest.fixture(scope="module")
def fold0():
    """(X_meta, y, train_ids, valid_ids) for fold 0; real data if present, else synthetic."""
    raw_ok = (DATA_DIR / RAW_FILES[("train", "new")]["categorical"]).exists() and FOLDS_PATH.exists()
    if raw_ok:
        from src.cv import load_folds
        from src.data import clean_impossible, load_raw, split_xy
        folds = load_folds()
        meta = clean_impossible(load_raw("train", "new", edges=False, verbose=False).meta)[0]
        X, y, _ = split_xy(meta.loc[folds.index])
        tr, va = folds.index[folds != 0], folds.index[folds == 0]
    else:
        X, y = _synthetic_meta(300)
        f = np.zeros(len(X), dtype=int)
        for k, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)):
            f[v] = k
        tr, va = X.index[f != 0], X.index[f == 0]
    return X, y, tr, va


def _make_data(kind, X, y):
    """Build the input frame for one data kind from the metadata frame X (same index)."""
    if kind == "meta":
        return X
    if kind == "meta_num":
        return X[META_NUM]
    if kind == "meta_group":
        return X[META_NUM + [SCAN_LOC_COL]]
    if kind == "nominal":
        return X[NOMINAL_COLS]
    if kind == "ordinal":
        return X[ORDINAL_COLS]
    if kind == "edges":
        return _synthetic_edges(X.index)
    if kind == "edges_cov":
        e = _synthetic_edges(X.index, site=X[SCAN_LOC_COL].fillna(2))
        return pd.concat([X[[SCAN_LOC_COL, AGE_COL]], e], axis=1)
    raise ValueError(kind)


# (name, factory, data kind, columns that must not be perturbed, pipeline tail)
IMPUTE_SCALE = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
CASES = [
    ("A5_ColumnDropper", lambda: ColumnDropper(SITE_COLUMNS), "meta", [], IMPUTE_SCALE),
    ("B1_median", lambda: make_imputer("median"), "meta_num", [], [("sc", StandardScaler())]),
    ("B2_indicator", lambda: make_imputer("indicator"), "meta_num", [], [("sc", StandardScaler())]),
    ("B4_knn", lambda: make_imputer("knn"), "meta_num", [], []),
    ("B5_iterative", lambda: make_imputer("iterative"), "meta_num", [], [("sc", StandardScaler())]),
    ("B6_group_site", lambda: GroupMedianImputer(SCAN_LOC_COL), "meta_group", [SCAN_LOC_COL],
     IMPUTE_SCALE),
    ("B6_group_agebin", lambda: GroupMedianImputer("age_bin"), "meta_num", [AGE_COL], IMPUTE_SCALE),
    ("C1_onehot", lambda: make_encoder("onehot"), "nominal", [], []),
    ("C3_ordered", lambda: OrderedCategoryEncoder(), "ordinal", [], IMPUTE_SCALE),
    ("C4_target", lambda: make_encoder("target"), "nominal", [], []),
    ("C5_onehot_rare", lambda: make_encoder("onehot_rare"), "nominal", [], []),
    ("C5_rare_grouper", lambda: RareLevelGrouper(), "nominal", [],
     [("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]),
    ("meta_pipeline_linear", lambda: make_meta_pipeline("linear"), "meta", [], []),
    ("meta_pipeline_linear_knn_target", lambda: make_meta_pipeline("linear", impute="knn", encode="target",
                                                                   scale="quantile"), "meta", [], []),
    ("meta_pipeline_group_rare", lambda: make_meta_pipeline("linear", impute="group", encode="rare_group",
                                                            scale="robust", drop_site=True), "meta",
     [SCAN_LOC_COL], []),
    ("meta_pipeline_tree", lambda: make_meta_pipeline("tree"), "meta", [], "hgb"),
    ("D3_AgeNormalizer", lambda: AgeNormalizer(), "meta", [AGE_COL], IMPUTE_SCALE),
    ("E4_TangentSpace", lambda: TangentSpaceTransformer(), "edges", [], []),
    ("E5_NetworkSummary", lambda: NetworkSummary(n_networks=3), "edges", [], []),
    ("E10_MeanEdgeRegressor", lambda: MeanEdgeRegressor(), "edges", [], []),
    ("F1_VarianceThreshold", lambda: make_variance_threshold(), "edges", [], []),
    ("F2_PCA", lambda: make_pca(10), "edges", [], []),
    ("F3_kbest_f", lambda: make_kbest(10), "edges", [], []),
    ("F3_kbest_mi", lambda: make_kbest(10, "mutual_info"), "edges", [], []),
    ("F4_l1", lambda: make_l1_selector(C=1.0, threshold="mean"), "edges", [], []),
    ("F4_elasticnet", lambda: make_l1_selector("elasticnet", C=1.0, threshold="mean"), "edges", [], []),
    ("F5_PLS", lambda: PLSTransformer(3), "edges", [], []),
    ("F6_ICA", lambda: make_ica(5), "edges", [], []),
    ("F6_NMF", lambda: NMFTransformer(5), "edges", [], []),
    ("F7_Boruta", lambda: BorutaSelector(n_estimators=50, max_iter=8, keep_tentative=True), "edges", [],
     "boruta"),
    ("F8_Stability", lambda: StabilitySelector(make_kbest(10), n_resamples=5, threshold=0.6), "edges", [],
     []),
    ("G1_standard", lambda: make_scaler("standard"), "meta_num", [], [("imp", SimpleImputer())]),
    ("G2_robust", lambda: make_scaler("robust"), "meta_num", [], [("imp", SimpleImputer())]),
    ("G2_quantile", lambda: make_scaler("quantile"), "meta_num", [], [("imp", SimpleImputer())]),
    ("G4_ComBat", lambda: FoldSafeComBat(), "edges_cov", [SCAN_LOC_COL], []),
    ("G4_ComBat_simple", lambda: FoldSafeComBat(backend="simple"), "edges_cov", [SCAN_LOC_COL], []),
    ("G5_ConfoundRegressor", lambda: ConfoundRegressor(), "edges_cov", [SCAN_LOC_COL], []),
]


# --------------------------------------------------------------------------------------
# Fitted-state comparison
# --------------------------------------------------------------------------------------
def _state(obj, depth=0):
    if depth > 8:
        return None
    if isinstance(obj, BaseEstimator) or hasattr(obj, "fit_arrays"):
        out = {k: _state(v, depth + 1) for k, v in vars(obj).items()
               if k.endswith("_") and not k.startswith("_")}
        if hasattr(obj, "steps"):
            out["steps"] = [_state(s, depth + 1) for _, s in obj.steps]
        return out
    if isinstance(obj, dict):
        return {k: _state(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_state(v, depth + 1) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(map(str, obj))
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return obj.copy()
    if isinstance(obj, np.ndarray):
        return obj.copy()
    if isinstance(obj, np.random.RandomState):
        return obj.get_state()[1].copy()
    if callable(obj):
        return getattr(obj, "__qualname__", type(obj).__name__)
    return obj


def _same(a, b, path="state"):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, (pd.DataFrame, pd.Series)):
        pd.testing.assert_frame_equal(pd.DataFrame(a), pd.DataFrame(b), obj=path)
    elif isinstance(a, np.ndarray):
        if a.dtype.kind in "fc":
            np.testing.assert_array_equal(a, b, err_msg=path)
        else:
            assert np.array_equal(a.astype(str), np.asarray(b).astype(str)), path
    elif isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b), path
    else:
        assert a == b, path


def _perturb(X, rows, keep):
    """Change the values of ``rows`` in every numeric column except ``keep``."""
    Xp = X.copy()
    rng = np.random.default_rng(123)
    for c in Xp.columns:
        if c in keep or not pd.api.types.is_numeric_dtype(Xp[c]):
            continue
        Xp[c] = Xp[c].astype(float)
        v = Xp.loc[rows, c]
        noise = rng.normal(0, 1, len(v))
        if c.endswith("thcolumn"):        # edges stay valid correlations
            Xp.loc[rows, c] = np.clip(v * 0.5 + 0.3 * noise, -0.95, 0.95)
        else:
            Xp.loc[rows, c] = v * 3 + 7 + noise
    return Xp


def _fit(est, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return est.fit(X, y)


@pytest.mark.parametrize("name,factory,kind,keep,tail", CASES, ids=[c[0] for c in CASES])
def test_fit_never_sees_validation(fold0, name, factory, kind, keep, tail):
    Xm, y, tr, va = fold0
    X = _make_data(kind, Xm, y)
    est = _fit(factory(), X.loc[tr], y.loc[tr])
    s1 = _state(est)
    assert s1, f"{name}: no fitted attributes found"
    out_va = est.transform(X.loc[va])
    assert np.shape(out_va)[0] == len(va)

    Xp = _perturb(X, va, keep)
    assert not Xp.loc[va].equals(X.loc[va])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.transform(Xp.loc[va])                        # transforming validation rows ...
    _same(s1, _state(est))                               # ... never changes fitted parameters

    est2 = _fit(clone(factory()), Xp.loc[tr], y.loc[tr])  # same training rows, perturbed validation
    _same(s1, _state(est2))


@pytest.mark.parametrize("name,factory,kind,keep,tail", CASES, ids=[c[0] for c in CASES])
def test_inside_pipeline_cross_val(name, factory, kind, keep, tail):
    Xm, y = _synthetic_meta(90)
    X = _make_data(kind, Xm, y)
    if kind.startswith("edges"):  # give the edge selectors a real signal to find
        last = X.columns[-1]
        y = (X[last] > X[last].median()).astype(int)
    if tail == "hgb":
        model = [("model", HistGradientBoostingClassifier(max_iter=20, categorical_features="from_dtype"))]
        tail = []
    else:
        model = [("model", LogisticRegression(max_iter=1000))]
        if tail == "boruta":
            tail = []
    pipe = Pipeline([("step", factory()), *tail, *model])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0),
                                 error_score="raise")
    assert np.isfinite(scores).all()


def test_calibrate_inside_cross_val():
    Xm, y = _synthetic_meta(120)
    for method in ("sigmoid", "isotonic"):
        pipe = Pipeline([("pre", make_meta_pipeline("linear")),
                         ("clf", calibrate(LogisticRegression(max_iter=1000), method=method, cv=3))])
        s = cross_val_score(pipe, Xm, y, cv=StratifiedKFold(3, shuffle=True, random_state=0),
                            error_score="raise")
        assert np.isfinite(s).all()


def test_combat_rejects_unseen_site_and_targets(fold0):
    Xm, y, tr, va = fold0
    X = _make_data("edges_cov", Xm, y)
    cb = FoldSafeComBat().fit(X.loc[tr])
    with pytest.raises(ValueError, match="not seen in fit"):
        cb.transform(X.loc[va].assign(**{SCAN_LOC_COL: 99.0}))
    with pytest.raises(ValueError, match="leakage"):
        FoldSafeComBat(covariate_cols=("ADHD_Outcome",)).fit(X.loc[tr].assign(ADHD_Outcome=1))
