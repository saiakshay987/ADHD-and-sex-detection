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

import numpy as np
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


def conn_spec(target: str, rep: str, model: str, with_meta: bool = True, meta: str = "default",
              **params) -> ModelSpec:
    """ModelSpec: metadata (optional) + connectome representation ``rep`` -> ``model``.

    target : 'adhd' or 'sex' (recorded in the name; the pipeline is the same).
    rep : one of REPS; model : one of MODELS. with_meta=True joins the metadata block through a
    ColumnTransformer; combat/confreg always load meta_clean for site and age.
    meta : 'default' (make_meta_pipeline, see module docstring) or 'recommended': the preprocessing of
        A's preprocessing.recommended_meta_spec for the model family (lr: median / one-hot / standard,
        site columns dropped; lgbm: native NaN and categoricals, site columns dropped, no calibration
        wrapper because the branch feeds a joint model).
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
    if meta not in ("default", "recommended"):
        raise ValueError("meta must be 'default' or 'recommended'")
    name = _spec_name(target, rep, model, with_meta, rep_p, model_p) + ("-recmeta" if meta == "recommended" else "")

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
            if meta == "recommended":
                from src.preprocessing import recommended_meta_spec
                rec = recommended_meta_spec(target, "lr" if linear else "lgbm", calibrate=False).fresh()
                mpipe = Pipeline(list(rec.steps[1:-1]))
            else:
                mpipe = (make_meta_pipeline(kind="linear") if linear
                         else make_meta_pipeline(kind="tree", encode="ordinal"))
            parts.append(("meta", mpipe, _MetaCols()))
        parts.append(("conn", conn, _ConnCols(covs)))
        union = ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0)
        return Pipeline([("blocks", BlockSelector(blocks)), ("union", union),
                         ("model", make_model(model, **dict(model_p)))])

    notes = (f"{'metadata' + (' (recommended preprocessing)' if meta == 'recommended' else '') + ' + ' if with_meta else ''}"
             f"{rep} ({block}) {rep_p} -> {model} {model_p}; "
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


# --------------------------------------------------------------------------------------
# P4 (stretch) models that do not fit the conn_spec pattern
# --------------------------------------------------------------------------------------
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone  # noqa: E402


class MKLSVC(BaseEstimator, ClassifierMixin):
    """E50. SVC on a weighted sum of two RBF kernels: metadata and tangent-space connectome.

    Input: the frame after BlockSelector(['meta_clean', 'edges_raw']). Metadata ->
    make_meta_pipeline('linear'); edges -> TangentSpaceTransformer(shrinkage) -> StandardScaler, both
    fitted on the rows given to fit(). Each RBF uses gamma = 1 / n_features (features are standardised).
    K = w K_meta + (1 - w) K_conn with w chosen from ``weights`` by inner StratifiedKFold(inner_splits)
    AUC on the same training rows (the unsupervised tangent reference is shared by the inner folds).
    The final SVC(kernel='precomputed', probability=True) is refitted on all rows with the chosen w.
    """

    def __init__(self, weights=(0.2, 0.4, 0.6, 0.8), C=1.0, shrinkage=0.2, mean_maxiter=3,
                 inner_splits=3, seed=SEED):
        self.weights = weights
        self.C = C
        self.shrinkage = shrinkage
        self.mean_maxiter = mean_maxiter
        self.inner_splits = inner_splits
        self.seed = seed

    def _features(self, X, fit=False, y=None):
        meta = X[[c for c in X.columns if c in META_COLS]]
        edges = X[[c for c in X.columns if c not in META_COLS]]
        if fit:
            self.meta_ = make_meta_pipeline(kind="linear").fit(meta, y)
            self.conn_ = Pipeline([("tangent", TangentSpaceTransformer(self.shrinkage, mean_init="logeuclid",
                                                                       mean_maxiter=self.mean_maxiter)),
                                   ("scale", StandardScaler()), ("out", "passthrough")],
                                  memory=_cache()).fit(edges, y)
        return np.asarray(self.meta_.transform(meta), dtype=float), self.conn_.transform(edges)

    @staticmethod
    def _rbf(A, B):
        from sklearn.metrics.pairwise import rbf_kernel
        return rbf_kernel(A, B, gamma=1.0 / A.shape[1])

    def fit(self, X, y, sample_weight=None):
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold
        from sklearn.svm import SVC
        y = np.asarray(y)
        M, T = self._features(X, fit=True, y=y)
        Km, Kc = self._rbf(M, M), self._rbf(T, T)
        scores = []
        skf = StratifiedKFold(self.inner_splits, shuffle=True, random_state=self.seed)
        for w in self.weights:
            K = w * Km + (1 - w) * Kc
            aucs = []
            for tr, va in skf.split(K, y):
                sw = None if sample_weight is None else np.asarray(sample_weight)[tr]
                svc = SVC(C=self.C, kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr], sample_weight=sw)
                aucs.append(roc_auc_score(y[va], svc.decision_function(K[np.ix_(va, tr)])))
            scores.append(np.mean(aucs))
        self.weight_ = float(self.weights[int(np.argmax(scores))])
        self.inner_auc_ = dict(zip(map(float, self.weights), map(float, scores)))
        self.M_, self.T_ = M, T
        self.svc_ = SVC(C=self.C, kernel="precomputed", probability=True, random_state=self.seed).fit(
            self.weight_ * Km + (1 - self.weight_) * Kc, y, sample_weight=sample_weight)
        self.classes_ = self.svc_.classes_
        return self

    def predict_proba(self, X):
        M, T = self._features(X)
        K = self.weight_ * self._rbf(M, self.M_) + (1 - self.weight_) * self._rbf(T, self.T_)
        return self.svc_.predict_proba(K)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def mkl_spec(target: str, **params) -> ModelSpec:
    """E50 ModelSpec: BlockSelector(meta_clean, edges_raw) -> MKLSVC(**params)."""
    blocks = [META_BLOCK, "edges_raw"]
    return ModelSpec(name=f"mkl-meta-tangent-{target}", blocks=blocks,
                     make=lambda: Pipeline([("blocks", BlockSelector(blocks)), ("model", MKLSVC(**params))]),
                     notes=f"MKL: RBF(meta) + RBF(tangent a={params.get('shrinkage', 0.2)}), weight by inner CV, "
                           "SVC precomputed")


class ShrunkMatrices(BaseEstimator, TransformerMixin):
    """STATELESS. Edges -> (n, 200, 200) shrunk correlation matrices (1-a)C + aI, repaired by ensure_pd."""

    def __init__(self, shrinkage=0.2):
        self.shrinkage = shrinkage

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return TangentSpaceTransformer(self.shrinkage)._mats(X)


def mdm_spec(target: str, shrinkage: float = 0.2, mean: str = "logeuclid") -> ModelSpec:
    """E51 ModelSpec: raw edges -> shrunk matrices -> pyriemann MDM (class means fitted per fold).

    mean='logeuclid' uses closed-form log-Euclidean class means with Riemannian distances (the full
    Riemannian class means cost ~90 s per fit); predict_proba is MDM's softmax of -distance^2.
    """
    from pyriemann.classification import MDM
    blocks = ["edges_raw"]
    return ModelSpec(name=f"mdm-{mean}-a{shrinkage}-{target}", blocks=blocks,
                     make=lambda: Pipeline([("blocks", BlockSelector(blocks)),
                                            ("mats", ShrunkMatrices(shrinkage)),
                                            ("model", MDM(metric={"mean": mean, "distance": "riemann"}))]),
                     notes=f"MDM, {mean} class means, Riemannian distance, shrinkage {shrinkage}")


# --------------------------------------------------------------------------------------
# Late fusion: probability averaging (average_fusion_spec) and stacking (late_fusion_spec, E20)
# --------------------------------------------------------------------------------------
class _SpecCols:
    """Columns of a sub-model after the outer BlockSelector: metadata columns (if it uses meta_clean)
    followed by the connectome columns (if it uses any other block), the order BlockSelector gives."""

    def __init__(self, meta=True, conn=True):
        self.meta, self.conn = meta, conn

    def __call__(self, X):
        return ([c for c in X.columns if c in META_COLS] if self.meta else []) +                ([c for c in X.columns if c not in META_COLS] if self.conn else [])


class LateFusionClassifier(BaseEstimator, ClassifierMixin):
    """Weighted mean of the class-1 probabilities of independently fitted sub-models.

    estimators : list of (name, unfitted estimator, columns), columns a callable X -> column list
    (as in ColumnTransformer). Each sub-model is cloned and fitted on its columns of the same rows.
    weights : one non-negative weight per estimator (normalised to sum 1); None = equal weights.
    sample_weight, if given, is routed to the final step of every sub-model.
    """

    def __init__(self, estimators, weights=None):
        self.estimators = estimators
        self.weights = weights

    def _w(self):
        w = np.ones(len(self.estimators)) if self.weights is None else np.asarray(self.weights, dtype=float)
        if len(w) != len(self.estimators) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be non-negative, one per estimator, not all zero")
        return w / w.sum()

    def fit(self, X, y, sample_weight=None):
        from src.cv import _weight_params
        self.weights_ = self._w()
        self.estimators_ = []
        for name, est, cols in self.estimators:
            est = clone(est)
            kw = {} if sample_weight is None else _weight_params(est, sample_weight)
            self.estimators_.append((name, est.fit(X[cols(X)], y, **kw), cols))
        self.classes_ = self.estimators_[0][1].classes_
        return self

    def predict_proba(self, X):
        p1 = sum(w * est.predict_proba(X[cols(X)])[:, 1]
                 for w, (_, est, cols) in zip(self.weights_, self.estimators_))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def _meta_lr_spec(target: str) -> ModelSpec:
    """Metadata only: make_meta_pipeline('linear') -> LogisticRegression(C=1)."""
    blocks = [META_BLOCK]
    return ModelSpec(name=f"lr-meta-{target}", blocks=blocks,
                     make=lambda: Pipeline([("blocks", BlockSelector(blocks)),
                                            ("meta", make_meta_pipeline(kind="linear")),
                                            ("model", make_model("lr"))]),
                     notes="metadata only, make_meta_pipeline('linear') -> LR C=1")


def _sub_model(spec: ModelSpec):
    """(estimator without its BlockSelector, column selector) for a sub-model of average_fusion_spec."""
    blocks = list(spec.blocks)
    if META_BLOCK in blocks and blocks[0] != META_BLOCK:
        raise ValueError(f"spec '{spec.name}': {META_BLOCK} must be its first block")
    est = spec.fresh()
    return Pipeline(est.steps[1:]), _SpecCols(meta=META_BLOCK in blocks, conn=blocks != [META_BLOCK])


def average_fusion_spec(target: str, weight: float = 0.5, meta: ModelSpec | None = None,
                        conn: ModelSpec | None = None) -> ModelSpec:
    """[C] Probability averaging of a metadata model and a connectome model for ``target`` ('adhd' or 'sex').

    P(class 1) = weight * P_meta + (1 - weight) * P_conn, the two models fitted separately on the same
    training rows inside the pipeline, so run_cv refits both per fold.
    meta : ModelSpec of the metadata model, blocks ['meta_clean'] only; default
           make_meta_pipeline('linear') -> LR C=1.
    conn : ModelSpec of the connectome model; default best_connectome_spec(target) (tangent space
           a=0.2 -> StandardScaler -> LR C=0.01, no metadata).
    Pipeline: BlockSelector(meta_clean + conn blocks) -> LateFusionClassifier; each sub-model is its
    spec's pipeline without the BlockSelector, fed the metadata / connectome columns. sample_weight
    reaches both sub-models (``model__sample_weight``). Early-fusion counterpart for sex: best_sex_spec().
    The stacked version used for E20 is late_fusion_spec.
    """
    if target not in TARGETS:
        raise ValueError("target must be 'adhd' or 'sex'")
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    meta = meta if meta is not None else _meta_lr_spec(target)
    conn = conn if conn is not None else best_connectome_spec(target)
    if list(meta.blocks) != [META_BLOCK]:
        raise ValueError(f"meta spec must use only the {META_BLOCK} block")
    blocks = list(dict.fromkeys([META_BLOCK] + list(conn.blocks)))

    def make():
        (m_est, m_cols), (c_est, c_cols) = _sub_model(meta), _sub_model(conn)
        return Pipeline([("blocks", BlockSelector(blocks)),
                         ("model", LateFusionClassifier([("meta", m_est, m_cols), ("conn", c_est, c_cols)],
                                                        weights=[weight, 1.0 - weight]))])

    return ModelSpec(name=f"late-{meta.name}+{conn.name}-w{weight:g}", blocks=blocks, make=make,
                     notes=f"late fusion: {weight:g} * P({meta.name}) + {1 - weight:g} * P({conn.name}); "
                           "both sub-models refitted per fold inside the pipeline")


class _Pick(BaseEstimator, TransformerMixin):
    """STATELESS. Keep the DataFrame columns that start with ``prefix`` (keep=True) or the others."""

    def __init__(self, prefix="tan_", keep=True):
        self.prefix, self.keep = prefix, keep

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[[c for c in X.columns if str(c).startswith(self.prefix) == self.keep]]


class TangentColumns(BaseEstimator, TransformerMixin):
    """FITTED. Replace the edge columns of a DataFrame by tangent-space columns ``tan_0..``.

    The metadata (non-edge) columns pass through unchanged, dtypes kept, so a metadata pipeline can
    still select them by name. The tangent reference mean is fitted on the rows given to fit()
    (unsupervised; memoised through C_CACHE_DIR like the conn_spec tangent step).
    """

    def __init__(self, tangent=None):
        self.tangent = tangent

    def _split(self, X):
        from src.connectome import EDGE_NAME_RE
        is_edge = [bool(EDGE_NAME_RE.match(str(c))) for c in X.columns]
        return ([c for c, e in zip(X.columns, is_edge) if not e],
                [c for c, e in zip(X.columns, is_edge) if e])

    def fit(self, X, y=None):
        import pandas as pd  # noqa: F401
        _, edges = self._split(X)
        self.tp_ = Pipeline([("tangent", clone(self.tangent)), ("out", "passthrough")], memory=_cache())
        self.tp_.fit(X[edges], y)
        return self

    def transform(self, X):
        import pandas as pd
        meta, edges = self._split(X)
        T = np.asarray(self.tp_.transform(X[edges]))
        tan = pd.DataFrame(T, index=X.index, columns=[f"tan_{i}" for i in range(T.shape[1])])
        return pd.concat([X[meta], tan], axis=1)


#: Rows behind late_fusion_spec (filled in from the E20 results).
LATE_FUSION_EXP_ID = "E20-late"


def _meta_member(target: str, method: str):
    from src.calibration import calibrated
    from src.models_adhd import best_adhd_spec, best_meta_sex_spec
    spec = best_adhd_spec() if target == "adhd" else best_meta_sex_spec()
    spec = calibrated(spec, method)
    return spec, Pipeline([("pick", _Pick("tan_", keep=False))] + list(spec.fresh().steps[1:]))


def _conn_member(target: str, method: str):
    """best_connectome_spec(target) split into its tangent step (hoisted) and the rest (member)."""
    from src.calibration import calibrate
    spec = best_connectome_spec(target)
    est = spec.fresh()
    branch = dict((n, t) for n, t, _ in est.named_steps["union"].transformers)["conn"]
    tangent = branch.named_steps["tangent"]
    rest = [(n, t) for n, t in branch.steps if n not in ("tangent", "out")]
    name, model = est.steps[-1]
    model = calibrate(model, method, cv=3) if method != "none" else model
    return spec, tangent, Pipeline([("pick", _Pick("tan_", keep=True))] + rest + [(name, model)])


def late_fusion_spec(target: str, calibration: str = "isotonic", weight: float | None = None,
                     meta: ModelSpec | None = None, conn: ModelSpec | None = None) -> ModelSpec:
    """[C] E20 late fusion: stacking of B's metadata model and C's connectome model for ``target``.

    Backward compatibility: if any of ``weight``, ``meta`` or ``conn`` is given, this returns
    average_fusion_spec(target, weight (default 0.5), meta, conn), the probability-averaging builder
    that late_fusion_spec was before Phase 2 (same pipeline and spec name). ensemble.fused_adhd_spec('late')
    relies on this. ``calibration`` applies to the stacking version only.

    Members (each calibrated with isotonic regression, cv=3, final step only as in
    calibration.calibrated, so the 2x weights still reach the model):
      - metadata: models_adhd.best_adhd_spec() for 'adhd', best_meta_sex_spec() for 'sex', unchanged;
      - connectome: best_connectome_spec(target) (tangent space a=0.2 -> StandardScaler -> LR C=0.01).
    StackingClassifier(final_estimator=LogisticRegression(random_state=SEED),
    cv=StratifiedKFold(5, shuffle, SEED), stack_method='predict_proba'); members are wrapped in
    ensemble.SWPipeline so the sample weights reach them and the meta-learner.

    Pipeline: BlockSelector(meta_clean, edges_raw) -> TangentColumns -> StackingClassifier.
    Reduction: the tangent reference mean (unsupervised) is fitted once per fit, on the rows given to
    fit(), and shared by the 5 stacking folds, instead of being refitted inside every stacking fold
    (30 tangent fits per outer fold otherwise). Outer validation rows are never seen; the shared
    reference only touches the stacking folds' level-1 inputs.

    Rows (5 folds, 2x weights, nested thresholds; results/C_phase2_summary.md):
      - E20-late (LATE_FUSION_EXP_ID, both targets): ADHD F1 0.886 +/- 0.013, Sex F1 0.752 +/- 0.025,
        project score 0.819 +/- 0.015; pooled OOF AUC ADHD 0.838, sex 0.843.
      - E20-late-sex (sex only, best_adhd_spec for ADHD): ADHD 0.885 +/- 0.011, Sex 0.752 +/- 0.025,
        score 0.818 +/- 0.015.
      - E20-early (one model on metadata + connectome): ADHD 0.848 +/- 0.006, Sex 0.747 +/- 0.021,
        score 0.797 +/- 0.009.
    Late fusion is clearly better than early fusion for ADHD (early fusion drowns the metadata in ~20k
    connectome features) and level with it for sex: +0.005 over best_sex_spec(), less than one fold SD,
    so best_sex_spec() was not changed. Expect about 1.5 min per fit (one tangent fit + 6 member fits).
    """
    if weight is not None or meta is not None or conn is not None:
        return average_fusion_spec(target, 0.5 if weight is None else weight, meta=meta, conn=conn)
    from sklearn.ensemble import StackingClassifier
    from sklearn.model_selection import StratifiedKFold
    from src.ensemble import SWPipeline
    if target not in TARGETS:
        raise ValueError("target must be 'adhd' or 'sex'")
    meta_spec_, _ = _meta_member(target, calibration)
    conn_spec_, _, _ = _conn_member(target, calibration)
    blocks = list(dict.fromkeys(list(meta_spec_.blocks) + list(conn_spec_.blocks)))

    def make():
        _, meta = _meta_member(target, calibration)
        _, tangent, conn = _conn_member(target, calibration)
        stack = StackingClassifier([("meta", SWPipeline(meta)), ("conn", SWPipeline(conn))],
                                   final_estimator=LogisticRegression(random_state=SEED),
                                   cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                   stack_method="predict_proba", n_jobs=None)
        return Pipeline([("blocks", BlockSelector(blocks)), ("tangent", TangentColumns(tangent)),
                         ("model", stack)])

    return ModelSpec(name=f"stack-{meta_spec_.name}+{conn_spec_.name}", blocks=blocks, make=make,
                     notes=f"late fusion: StackingClassifier(cv=5, LR) over {meta_spec_.name} and "
                           f"{conn_spec_.name} (members calibrated: {calibration}); tangent reference "
                           "fitted once per fit and shared by the stacking folds")
