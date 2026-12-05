"""[C] Builders for the sex classifiers and the connectome models of both targets.

``conn_spec(target, rep, model, with_meta=True, **params)`` builds a ModelSpec whose pipeline is

    BlockSelector(blocks) -> ColumnTransformer(meta branch | connectome branch) -> model

Every fitted step (PCA, selectors, tangent reference mean, ComBat, clustering, scalers) sits inside
the pipeline, so ``run_cv`` refits it on the training rows of every fold.

Representations (``rep``) and their parameters
----------------------------------------------
raw        edges_raw, passthrough
fisherz    edges_fisherz, passthrough
pca        edges_fisherz -> VarianceThreshold -> PCA(n_components=100)
tangent    edges_raw -> TangentSpaceTransformer(shrinkage=0.1); Riemannian reference mean from a
           log-Euclidean start, mean_maxiter=3 iterations (see connectome.TangentSpaceTransformer)
nodestats  node_stats (cached); posneg=False drops the positive/negative strength columns
topk       edges_fisherz -> [SelectKBest(prefilter_k, ANOVA F)] -> SelectKBest(k=300, score='f_classif' | 'mutual_info')
netsum     edges_raw -> NetworkSummary('cluster', n_networks=7) (KMeans fitted per fold)
graph      graph_metrics (cached)
netgraph   netsum on edges_raw + graph_metrics, side by side
pls        edges_fisherz -> PLSTransformer(n_components=20)
enet       edges_fisherz -> [SelectKBest(prefilter_k)] -> StandardScaler -> elastic-net SelectFromModel(l1_C=0.1, l1_ratio=0.5)
combat     edges_fisherz + scan location + age -> FoldSafeComBat (site batch, age covariate)
confreg    edges_fisherz + scan location + age -> ConfoundRegressor (age + site dummies)
eigen      eigen_spectrum (cached)
partial    partial_corr_edges (cached)
ica        edges_fisherz -> FastICA(n_components=50)
nmf        edges_raw -> NMFTransformer(n_components=50, shift=1)
boruta     edges_fisherz -> SelectKBest(prefilter_k=1000) -> BorutaSelector
subjz      edges_subject_z (cached), then optional ``then`` in {None, 'pca', 'topk'}
meanreg    edges_meanreg (cached), then optional ``then`` in {None, 'pca', 'topk'}

``partial``, ``combat`` and ``confreg`` also accept ``then``. Models (``model``): lr
(LogisticRegression, C=1), linsvm (LinearSVC wrapped in CalibratedClassifierCV(sigmoid, cv=3) for
probabilities), lgbm (LightGBM defaults), plus bag (BaggingClassifier of lr) and gp
(GaussianProcessClassifier, no sample weights). Linear models get a StandardScaler on the connectome
branch; the metadata branch is ``make_meta_pipeline(kind='linear')`` for linear models and
``make_meta_pipeline(kind='tree', encode='ordinal')`` for LightGBM (numeric codes, NaN kept, because
the union is a numeric array). Any parameter not listed above goes to the model
(e.g. C=0.1, class_weight='balanced', colsample_bytree=0.3).

Expensive fitted connectome steps can be memoised with joblib by setting the environment variable
C_CACHE_DIR; the cache key includes the training rows and labels, so it never shares a fit between
folds (it only avoids refitting the same step on the same rows for a second model).
"""
from __future__ import annotations

import os
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import BaggingClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

from src.config import N_JOBS, SEED
from src.connectome import NODE_STAT_NAMES, NetworkSummary, TangentSpaceTransformer
from src.data import AGE_COL, CATEGORICAL_COLS, QUANTITATIVE_COLS, SCAN_LOC_COL
from src.features import BlockSelector
from src.harmonize import ConfoundRegressor, FoldSafeComBat
from src.preprocessing import make_meta_pipeline
from src.selection import (BorutaSelector, NMFTransformer, PLSTransformer, make_ica, make_kbest,
                           make_l1_selector, make_pca)
from src.spec import ModelSpec

META_BLOCK = "meta_clean"
META_COLS = frozenset(CATEGORICAL_COLS + QUANTITATIVE_COLS)
TARGETS = ("adhd", "sex")
MODELS = ("lr", "linsvm", "lgbm", "bag", "gp")
LINEAR_MODELS = ("lr", "linsvm", "bag", "gp")

#: rep -> (connectome block, default parameters)
REPS = {
    "raw": ("edges_raw", {}),
    "fisherz": ("edges_fisherz", {}),
    "pca": ("edges_fisherz", {"n_components": 100}),
    "tangent": ("edges_raw", {"shrinkage": 0.1, "mean_maxiter": 3}),
    "nodestats": ("node_stats", {"posneg": True}),
    "topk": ("edges_fisherz", {"k": 300, "score": "f_classif", "prefilter_k": None}),
    "netsum": ("edges_raw", {"n_networks": 7}),
    "graph": ("graph_metrics", {}),
    "netgraph": (("edges_raw", "graph_metrics"), {"n_networks": 7}),
    "pls": ("edges_fisherz", {"n_components": 20}),
    "enet": ("edges_fisherz", {"l1_C": 0.1, "l1_ratio": 0.5, "prefilter_k": None}),
    "combat": ("edges_fisherz", {"then": None}),
    "confreg": ("edges_fisherz", {"then": None}),
    "eigen": ("eigen_spectrum", {}),
    "partial": ("partial_corr_edges", {"then": None}),
    "ica": ("edges_fisherz", {"n_components": 50}),
    "nmf": ("edges_raw", {"n_components": 50, "nmf_max_iter": 500}),
    "boruta": ("edges_fisherz", {"prefilter_k": 1000, "boruta_max_iter": 100}),
    "subjz": ("edges_subject_z", {"then": None}),
    "meanreg": ("edges_meanreg", {"then": None}),
}
#: parameters of ``then`` (secondary reduction on an edge block); also accepted for those reps
THEN_PARAMS = {"pca": {"n_components": 100}, "topk": {"k": 300, "score": "f_classif"}}
REP_KEYS = {k for _, d in REPS.values() for k in d} | {k for d in THEN_PARAMS.values() for k in d}
COVARIATE_REPS = ("combat", "confreg")


# --------------------------------------------------------------------------------------
# column selectors (module-level classes so the pipelines pickle)
# --------------------------------------------------------------------------------------
class _MetaCols:
    def __call__(self, X):
        return [c for c in X.columns if c in META_COLS]


class _ConnCols:
    """Connectome columns, optionally preceded by covariate columns from the metadata."""

    def __init__(self, covariates=()):
        self.covariates = tuple(covariates)

    def __call__(self, X):
        return list(self.covariates) + [c for c in X.columns if c not in META_COLS]


class _EdgeCols:
    """Edge columns ('<r>throw_<c>thcolumn') or, with edges=False, the other connectome columns."""

    def __init__(self, edges=True):
        self.edges = edges

    def __call__(self, X):
        from src.connectome import EDGE_NAME_RE
        return [c for c in X.columns if c not in META_COLS and bool(EDGE_NAME_RE.match(c)) == self.edges]


def _drop_posneg(X):
    keep = [c for c in X.columns if not c.startswith(("pos_strength", "neg_strength"))]
    return X[keep]


def _cache():
    d = os.environ.get("C_CACHE_DIR")
    if not d:
        return None
    from joblib import Memory
    return Memory(d, verbose=0)


# --------------------------------------------------------------------------------------
# connectome branch
# --------------------------------------------------------------------------------------
def _then_steps(then, p):
    if then is None:
        return []
    if then == "pca":
        return [("vt", VarianceThreshold()), ("pca", make_pca(p.get("n_components", 100)))]
    if then == "topk":
        return [("kbest", make_kbest(p.get("k", 300), p.get("score", "f_classif")))]
    raise ValueError(f"then must be None, 'pca' or 'topk', got {then!r}")


def _conn_steps(rep: str, p: dict) -> list:
    if rep in ("raw", "fisherz", "graph", "eigen"):
        return []
    if rep == "nodestats":
        return [] if p["posneg"] else [("noposneg", FunctionTransformer(_drop_posneg,
                                                                        feature_names_out=None))]
    if rep == "pca":
        return [("vt", VarianceThreshold()), ("pca", make_pca(p["n_components"]))]
    if rep == "tangent":
        return [("tangent", TangentSpaceTransformer(shrinkage=p["shrinkage"], mean_init="logeuclid",
                                                    mean_maxiter=p["mean_maxiter"]))]
    if rep == "topk":
        pre = [("prefilter", make_kbest(p["prefilter_k"]))] if p.get("prefilter_k") else []
        return pre + [("kbest", make_kbest(p["k"], p["score"]))]
    if rep == "netsum":
        return [("netsum", NetworkSummary("cluster", n_networks=p["n_networks"]))]
    if rep == "netgraph":
        both = ColumnTransformer([("netsum", NetworkSummary("cluster", n_networks=p["n_networks"]),
                                   _EdgeCols(True)), ("graph", "passthrough", _EdgeCols(False))],
                                 sparse_threshold=0.0)
        return [("netgraph", both)]
    if rep == "pls":
        return [("pls", PLSTransformer(p["n_components"]))]
    if rep == "enet":
        pre = [("prefilter", make_kbest(p["prefilter_k"]))] if p.get("prefilter_k") else []
        return pre + [("scale0", StandardScaler()),
                ("enet", make_l1_selector("elasticnet", C=p["l1_C"], l1_ratio=p["l1_ratio"],
                                          max_iter=p.get("l1_max_iter", 200)))]
    if rep == "combat":
        return [("combat", FoldSafeComBat(SCAN_LOC_COL, (AGE_COL,)))] + _then_steps(p["then"], p)
    if rep == "confreg":
        return [("confreg", ConfoundRegressor(SCAN_LOC_COL, (AGE_COL,)))] + _then_steps(p["then"], p)
    if rep == "ica":
        return [("vt", VarianceThreshold()), ("ica", make_ica(p["n_components"]))]
    if rep == "nmf":
        return [("nmf", NMFTransformer(p["n_components"], shift=1.0, max_iter=p["nmf_max_iter"]))]
    if rep == "boruta":
        return [("kbest", make_kbest(p["prefilter_k"])), ("boruta", BorutaSelector(max_iter=p["boruta_max_iter"]))]
    if rep in ("partial", "subjz", "meanreg"):
        return _then_steps(p["then"], p)
    raise ValueError(f"unknown rep {rep!r}; choose from {sorted(REPS)}")


def make_model(model: str, **kw):
    """Final estimator. ``kw`` are model parameters (C, class_weight, LightGBM parameters ...)."""
    if model == "lr":
        return LogisticRegression(**{"C": 1.0, "max_iter": 5000, "random_state": SEED, **kw})
    if model == "linsvm":
        cal = kw.pop("calib_cv", 3)
        svc = LinearSVC(**{"C": 1.0, "max_iter": 20000, "random_state": SEED, **kw})
        return CalibratedClassifierCV(svc, method="sigmoid", cv=cal)
    if model == "lgbm":
        return LGBMClassifier(**{"random_state": SEED, "n_jobs": N_JOBS, "deterministic": True,
                                 "force_row_wise": True, "verbose": -1, **kw})
    if model == "bag":
        lr_kw = {k[3:]: v for k, v in kw.items() if k.startswith("lr_")}
        kw = {k: v for k, v in kw.items() if not k.startswith("lr_")}
        return BaggingClassifier(make_model("lr", **lr_kw),
                                 **{"n_estimators": 50, "max_features": 0.1, "random_state": SEED,
                                    "n_jobs": N_JOBS, **kw})
    if model == "gp":
        from sklearn.gaussian_process import GaussianProcessClassifier
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel
        kernel = kw.pop("kernel", ConstantKernel(1.0) * RBF(length_scale=10.0))
        return GaussianProcessClassifier(kernel=kernel, **{"random_state": SEED, **kw})
    raise ValueError(f"unknown model {model!r}; choose from {MODELS}")


def _split_params(rep: str, params: dict) -> tuple[dict, dict]:
    rep_p = dict(REPS[rep][1])
    model_p = {}
    for k, v in params.items():
        (rep_p if k in REP_KEYS or k == "l1_max_iter" else model_p)[k] = v
    if "then" in rep_p and rep_p["then"] is not None:
        rep_p = {**THEN_PARAMS[rep_p["then"]], **rep_p}
    return rep_p, model_p


def _spec_name(target, rep, model, with_meta, rep_p, model_p) -> str:
    bits = [model, rep] + [f"{k}{v}" for k, v in sorted(rep_p.items()) if v is not None]
    bits += [f"{k}{v}" for k, v in sorted(model_p.items())]
    return "-".join(map(str, bits)) + ("-meta" if with_meta else "-conn") + f"-{target}"


def conn_spec(target: str, rep: str, model: str, with_meta: bool = True, **params) -> ModelSpec:
    """ModelSpec: metadata (optional) + connectome representation ``rep`` -> ``model``.

    target : 'adhd' or 'sex' (recorded in the name; the pipeline is the same).
    rep : one of REPS; model : one of MODELS. with_meta=True joins the metadata block through a
    ColumnTransformer; combat/confreg always load meta_clean for site and age.
    params : representation parameters (see module docstring), the rest go to the model.
    """
    if target not in TARGETS:
        raise ValueError("target must be 'adhd' or 'sex'")
    if rep not in REPS:
        raise ValueError(f"unknown rep {rep!r}; choose from {sorted(REPS)}")
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {MODELS}")
    rep_p, model_p = _split_params(rep, params)
    block = REPS[rep][0]
    conn_blocks = list(block) if isinstance(block, tuple) else [block]
    covs = (SCAN_LOC_COL, AGE_COL) if rep in COVARIATE_REPS else ()
    blocks = ([META_BLOCK] if (with_meta or covs) else []) + conn_blocks
    linear = model in LINEAR_MODELS
    name = _spec_name(target, rep, model, with_meta, rep_p, model_p)

    def make():
        steps = _conn_steps(rep, rep_p)
        if linear:
            steps.append(("scale", StandardScaler()))
        if not steps:
            steps = [("identity", "passthrough")]
        mem = _cache() if rep in ("tangent", "ica", "nmf", "boruta", "enet", "combat", "pls") else None
        if mem is not None:
            steps.append(("out", "passthrough"))     # so every real step is memoised
        conn = Pipeline(steps, memory=mem)
        parts = []
        if with_meta:
            meta = (make_meta_pipeline(kind="linear") if linear
                    else make_meta_pipeline(kind="tree", encode="ordinal"))
            parts.append(("meta", meta, _MetaCols()))
        parts.append(("conn", conn, _ConnCols(covs)))
        union = ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0)
        return Pipeline([("blocks", BlockSelector(blocks)), ("union", union),
                         ("model", make_model(model, **dict(model_p)))])

    notes = (f"{'metadata + ' if with_meta else ''}{rep} ({block}) {rep_p} -> {model} {model_p}; "
             f"all fitted steps inside the pipeline")
    return ModelSpec(name=name, blocks=blocks, make=make, notes=notes)


# --------------------------------------------------------------------------------------
# Hand-off (Person C). Updated as Phase 1 results come in; see results/C_phase1_summary.md.
# --------------------------------------------------------------------------------------
#: Row behind best_sex_spec(): metadata + tangent space (a=0.2) -> LR C=0.01, 2x weights, nested threshold.
BEST_SEX_EXP_ID = "E14-best-lr-C0.01"
#: Rows behind best_connectome_spec(target) (connectome only, no metadata).
BEST_CONN_EXP_IDS = {"adhd": "CONN-tangent-adhd", "sex": "CONN-tangent-sex"}

#: (rep, model, params) of each hand-off row, rebuilt with conn_spec.
_TANGENT_BEST = ("tangent", "lr", {"shrinkage": 0.2, "C": 0.01})


def best_sex_spec() -> ModelSpec:
    """[C] The best Sex_F model: metadata + tangent-space connectome -> logistic regression.

    Row E14-best-lr-C0.01: Sex F1 0.747 +/- 0.021 (5 folds, sample_weight='2x', threshold='nested'),
    project score 0.810 +/- 0.012 with the reference ADHD model. Pipeline: BlockSelector(meta_clean,
    edges_raw) -> ColumnTransformer(make_meta_pipeline('linear') | TangentSpaceTransformer(shrinkage
    0.2, Riemannian reference mean from the training fold, log-Euclidean start + 3 iterations) ->
    StandardScaler) -> LogisticRegression(C=0.01). Shrinkage 0.2 was the best of 0.05/0.1/0.2
    (E14-a*, C=1: 0.708 / 0.713 / 0.725); C=0.01 beat C=1 (0.725) and C=0.1 (0.741).
    Expect about 30-60 s per fit (the Riemannian mean on 200x200 matrices).
    """
    rep, model, params = _TANGENT_BEST
    return conn_spec("sex", rep, model, with_meta=True, **params)


def best_connectome_spec(target: str) -> ModelSpec:
    """[C] The best connectome-only model (no metadata) for ``target`` ('adhd' or 'sex').

    Both targets: tangent space (shrinkage 0.2) -> StandardScaler -> LogisticRegression(C=0.01),
    the configuration of E14-best-lr-C0.01 without the metadata branch.
    - 'sex': row CONN-tangent-sex, Sex F1 0.742 +/- 0.028 (PCA-100 + LR, CONN-pca-sex: 0.668 +/- 0.014).
    - 'adhd': row CONN-tangent-adhd, ADHD F1 0.850 +/- 0.002, accuracy 0.686 = the ADHD prevalence:
      the nested thresholds (0.20-0.28) label almost every child ADHD, so the connectome alone carries
      little ADHD signal (CONN-pca-adhd is the same, 0.850 +/- 0.001). Useful for ablations/ensembles,
      not as a stand-alone ADHD model.
    """
    if target not in TARGETS:
        raise ValueError("target must be 'adhd' or 'sex'")
    rep, model, params = _TANGENT_BEST
    return conn_spec(target, rep, model, with_meta=False, **params)
