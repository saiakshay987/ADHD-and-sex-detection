"""[B] Metadata classifiers for the ADHD (and metadata Sex_F) targets, as ModelSpec factories.

``meta_model_spec(target, model, features, class_weight, **params)`` builds one ModelSpec on the
``meta_clean`` block. Every spec is ``BlockSelector -> [feature steps] -> meta ColumnTransformer ->
model`` and the last step is named ``model`` so the harness can route ``sample_weight`` to it.

Models
------
lr_l1, lr_l2, lr_en   logistic regression (L1 / L2 / elastic net)       linear preprocessing
linsvm                LinearSVC + sigmoid calibration (for probabilities) linear preprocessing
rbfsvm                SVC(rbf, probability=True)                         linear preprocessing
knn, lda              kNN / LDA(shrinkage='auto'); no ``sample_weight`` in fit, so they are wrapped
                      in ReplicateWeights (weights 1 and 2 -> a female-ADHD row is used twice)
rf, et                random forest / extra trees (NaN handled natively)  tree preprocessing
xgb, lgbm, catboost   gradient boosting                                  tree preprocessing

Feature sets (``features``) are '+'-joined parts: 'base', 'sdq' (D1 drop derived SDQ sums),
'ratios' (D2 ratio features, built before the SDQ cleanup), 'agebin' (D3 age-bin category),
'agenorm' (D3 SDQ z-scores within age bin, fitted on the training fold), 'hand' (D4 handedness).
'eng' is shorthand for 'ratios+sdq+agebin+agenorm+hand'.

class_weight: None or 'balanced'. 'balanced' means class_weight='balanced' for sklearn / LightGBM,
auto_class_weights='Balanced' for CatBoost, scale_pos_weight (n_neg / n_pos of the training fold)
for XGBoost and equal priors for LDA. It multiplies with ``sample_weight`` when both are used.
kNN has no class-weight option and raises.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC

from src.config import N_JOBS, SEED
from src.data import NOMINAL_COLS, NUMERIC_COLS, VALID_CODES
from src.features import BlockSelector
from src.features_meta import (AGE_BIN_LABELS, RATIO_FEATURES, AgeBinner, AgeNormalizer,
                               HandednessCategorizer, RatioFeatures, SDQCleaner)
from src.preprocessing import make_meta_pipeline
from src.spec import ModelSpec

META_BLOCKS = ["meta_clean"]
MODELS = ["lr_l1", "lr_l2", "lr_en", "linsvm", "rbfsvm", "rf", "et", "xgb", "lgbm", "catboost", "knn", "lda"]
LINEAR_MODELS = {"lr_l1", "lr_l2", "lr_en", "linsvm", "rbfsvm", "knn", "lda"}
HANDEDNESS_LEVELS = ["left", "mixed", "right"]
FEATURE_PARTS = ["base", "sdq", "ratios", "agebin", "agenorm", "hand"]


# --------------------------------------------------------------------------------------
# Wrappers for estimators without sample_weight / class weights
# --------------------------------------------------------------------------------------
class ReplicateWeights(ClassifierMixin, BaseEstimator):
    """Give an estimator without ``sample_weight`` integer row weights by repeating rows.

    fit(X, y, sample_weight): row i is used round(w_i) times (weights must be integers, which the
    project weights 1 and 2 are). Exact for kNN voting; for LDA it weights class means and
    covariance the same way a weight would.
    """

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y)
        if sample_weight is None:
            idx = np.arange(len(y))
        else:
            w = np.asarray(sample_weight, dtype=float)
            reps = np.rint(w).astype(int)
            if not np.allclose(w, reps) or (reps < 1).any():
                raise ValueError("ReplicateWeights needs positive integer weights")
            idx = np.repeat(np.arange(len(y)), reps)
        Xr = X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]
        self.estimator_ = clone(self.estimator).fit(Xr, y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


class PosWeightBalanced(ClassifierMixin, BaseEstimator):
    """Class-balanced boosting for XGBoost: scale_pos_weight = n_neg / n_pos of the training labels."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y)
        spw = float((y == 0).sum() / max((y == 1).sum(), 1))
        self.estimator_ = clone(self.estimator).set_params(scale_pos_weight=spw)
        self.estimator_.fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def _make_model(model: str, class_weight: str | None, params: dict):
    """A fresh classifier for ``model`` with ``params`` overriding the defaults."""
    if class_weight not in (None, "balanced"):
        raise ValueError("class_weight must be None or 'balanced'")
    bal = class_weight == "balanced"
    cw = {"class_weight": "balanced"} if bal else {}
    p = dict(params)
    if model == "lr_l1":
        return LogisticRegression(**{"penalty": "l1", "solver": "liblinear", "C": 1.0, "max_iter": 2000,
                                     "random_state": SEED, **cw, **p})
    if model == "lr_l2":
        return LogisticRegression(**{"C": 1.0, "max_iter": 2000, "random_state": SEED, **cw, **p})
    if model == "lr_en":
        return LogisticRegression(**{"penalty": "elasticnet", "solver": "saga", "l1_ratio": 0.5, "C": 1.0,
                                     "max_iter": 5000, "random_state": SEED, **cw, **p})
    if model == "linsvm":
        base = LinearSVC(**{"C": 0.1, "dual": "auto", "max_iter": 20000, "random_state": SEED, **cw, **p})
        return CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    if model == "rbfsvm":
        return SVC(**{"C": 1.0, "gamma": "scale", "probability": True, "random_state": SEED, **cw, **p})
    if model in ("rf", "et"):
        cls = RandomForestClassifier if model == "rf" else ExtraTreesClassifier
        return cls(**{"n_estimators": 500, "min_samples_leaf": 2, "random_state": SEED, "n_jobs": N_JOBS,
                      **cw, **p})
    if model == "xgb":
        from xgboost import XGBClassifier
        est = XGBClassifier(**{"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8,
                               "colsample_bytree": 0.8, "tree_method": "hist", "eval_metric": "logloss",
                               "random_state": SEED, "n_jobs": N_JOBS, "verbosity": 0, **p})
        return PosWeightBalanced(est) if bal else est
    if model == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**{"random_state": SEED, "n_jobs": N_JOBS, "deterministic": True,
                                 "force_row_wise": True, "verbose": -1, **cw, **p})
    if model == "catboost":
        from catboost import CatBoostClassifier
        extra = {"auto_class_weights": "Balanced"} if bal else {}
        return CatBoostClassifier(**{"iterations": 300, "depth": 4, "learning_rate": 0.05,
                                     "random_seed": SEED, "thread_count": N_JOBS, "verbose": 0,
                                     "allow_writing_files": False, **extra, **p})
    if model == "knn":
        if bal:
            raise ValueError("kNN has no class-weight option")
        return ReplicateWeights(KNeighborsClassifier(**{"n_neighbors": 25, "n_jobs": N_JOBS, **p}))
    if model == "lda":
        lda = {"solver": "lsqr", "shrinkage": "auto", **p}
        if bal:
            lda["priors"] = [0.5, 0.5]
        return ReplicateWeights(LinearDiscriminantAnalysis(**lda))
    raise ValueError(f"unknown model {model!r}; choose from {MODELS}")


# --------------------------------------------------------------------------------------
# Feature sets
# --------------------------------------------------------------------------------------
def parse_features(features: str) -> list[str]:
    """'eng' -> its parts; 'sdq+hand' -> ['sdq', 'hand']; 'base' -> []."""
    if features == "eng":
        return ["ratios", "sdq", "agebin", "agenorm", "hand"]
    parts = [p for p in features.split("+") if p and p != "base"]
    bad = [p for p in parts if p not in FEATURE_PARTS]
    if bad:
        raise ValueError(f"unknown feature part(s) {bad}; use {FEATURE_PARTS} joined with '+', or 'eng'")
    return parts


def _feature_steps(parts: list[str], ratio_features=None) -> list[tuple]:
    """Fold-safe transformer steps, in the order ratios -> SDQ cleanup -> age normalisation -> bins."""
    steps = []
    if "ratios" in parts:
        steps.append(("ratios", RatioFeatures(features=ratio_features)))
    if "sdq" in parts or "ratios" in parts:      # ratios use the composites, which are dropped after
        steps.append(("sdq", SDQCleaner()))
    if "agenorm" in parts:
        steps.append(("agenorm", AgeNormalizer()))
    if "agebin" in parts:
        steps.append(("agebin", AgeBinner()))
    if "hand" in parts:
        steps.append(("hand", HandednessCategorizer()))
    return steps


def _meta_transformer(kind: str, encode: str | None, parts: list[str], ratio_features=None):
    ratio_cols = list(ratio_features or RATIO_FEATURES) if "ratios" in parts else []
    nominal_extra = (["age_bin"] if "agebin" in parts else []) + (["handedness"] if "hand" in parts else [])
    ct = make_meta_pipeline(kind=kind, encode=encode, numeric_cols=list(NUMERIC_COLS) + ratio_cols,
                            nominal_cols=list(NOMINAL_COLS) + nominal_extra)
    if kind == "tree" and encode in (None, "native"):   # fixed category lists: no information from the data
        ct.set_params(cat__categories={**VALID_CODES, "age_bin": AGE_BIN_LABELS,
                                       "handedness": HANDEDNESS_LEVELS})
    return ct


def meta_model_spec(target: str, model: str, features: str = "base", class_weight: str | None = None,
                    ratio_features=None, **params) -> ModelSpec:
    """ModelSpec for ``model`` on the cleaned metadata, for ``target`` ('adhd' or 'sex').

    model : one of MODELS. features : 'base' | 'sdq' | 'eng' | '+'-joined parts (module docstring).
    class_weight : None | 'balanced'. params : override the model's defaults. random_state=SEED and
    n_jobs=N_JOBS are set wherever the estimator takes them.

    Linear models use make_meta_pipeline(kind='linear') (median impute, one-hot, scale). lgbm uses
    kind='tree' with native NaN and native categoricals (as reference_meta_spec); the other tree models
    use kind='tree' with ordinal-coded categoricals and native NaN.
    """
    if target not in ("adhd", "sex"):
        raise ValueError("target must be 'adhd' or 'sex'")
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {MODELS}")
    parts = parse_features(features)
    kind = "linear" if model in LINEAR_MODELS else "tree"
    encode = "ordinal" if model in ("rf", "et", "xgb", "catboost") else None
    _make_model(model, class_weight, params)                      # validate eagerly

    def make():
        return Pipeline([("blocks", BlockSelector(META_BLOCKS)), *_feature_steps(parts, ratio_features),
                         ("meta", _meta_transformer(kind, encode, parts, ratio_features)),
                         ("model", _make_model(model, class_weight, params))])

    name = f"{target}-{model}-{features}" + ("-cw" if class_weight else "")
    note = (f"{model} on meta_clean, features={features}, class_weight={class_weight}"
            + (f", params={params}" if params else ""))
    return ModelSpec(name=name, blocks=list(META_BLOCKS), make=make, notes=note)


def custom_meta_spec(name: str, make_estimator: Callable, kind: str = "linear", encode: str | None = None,
                     features: str = "base", make_sampler: Callable | None = None, notes: str = "") -> ModelSpec:
    """ModelSpec for any estimator on the metadata, optionally with a resampling step (imblearn Pipeline).

    make_estimator / make_sampler are zero-argument factories (fresh objects on every call). The sampler runs
    only when the pipeline is fitted, so validation rows are never resampled. imblearn pipelines cannot take
    row weights: use sample_weight='none' with them.
    """
    parts = parse_features(features)

    def make():
        steps = [("blocks", BlockSelector(META_BLOCKS)), *_feature_steps(parts),
                 ("meta", _meta_transformer(kind, encode, parts))]
        if make_sampler is not None:
            from imblearn.pipeline import Pipeline as ImbPipeline
            return ImbPipeline(steps + [("sampler", make_sampler()), ("model", make_estimator())])
        return Pipeline(steps + [("model", make_estimator())])

    return ModelSpec(name, list(META_BLOCKS), make, notes=notes)


# --------------------------------------------------------------------------------------
# Optuna search spaces (E23)
# --------------------------------------------------------------------------------------
def suggest_params(trial, model: str) -> dict:
    """Hyper-parameters for ``model`` from an Optuna trial. Tree-ensemble sizes are kept small so that
    nested tuning (30 trials x 3 inner folds in every outer fold) stays affordable."""
    if model == "lr_l2":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    if model == "lr_l1":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    if model == "lr_en":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True),
                "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.95)}
    if model == "linsvm":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    if model == "rbfsvm":
        return {"C": trial.suggest_float("C", 1e-2, 30.0, log=True),
                "gamma": trial.suggest_float("gamma", 1e-4, 1e-1, log=True)}
    if model in ("rf", "et"):
        depth = trial.suggest_int("max_depth", 2, 14)
        return {"n_estimators": 300, "max_depth": depth,
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
                "max_features": trial.suggest_float("max_features", 0.2, 1.0)}
    if model == "xgb":
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)}
    if model == "lgbm":
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 4, 24),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 40),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0), "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)}
    if model == "catboost":
        return {"iterations": trial.suggest_int("iterations", 100, 300, step=50),
                "depth": trial.suggest_int("depth", 3, 6),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True)}
    raise ValueError(f"no search space for {model!r}")


# --------------------------------------------------------------------------------------
# Hand-off to A and C: the best metadata-only models
# --------------------------------------------------------------------------------------
#: Rows that justify the choices below (Table 1 ids in results/rows/).
BEST_ADHD_EXP_ID = "E23-et"
BEST_META_SEX_EXP_ID = "E22-lr_en"

#: Optuna parameters from the single all-train-dev search (results/B_params_et.json): 30 trials, TPESampler(seed=42),
#: inner 3-fold CV, weighted F1 of the target at its best threshold. Baked in so the spec needs no file.
_BEST_ET_PARAMS = {  # ADHD only; the sex model uses default elastic net
    "adhd": {"n_estimators": 300, "max_depth": 5, "min_samples_leaf": 20, "max_features": 0.3231025526244519},
}


def best_adhd_spec() -> ModelSpec:
    """[B] The best ADHD model on its best feature set, as a ModelSpec.

    ExtraTrees (Optuna-tuned) on the base metadata block (``meta_clean``, tree preprocessing with ordinal-coded
    categoricals and native NaN), no class weights. Justified by row ``BEST_ADHD_EXP_ID`` (E23-et).
    Use it with ``sample_weight='2x'`` and ``threshold='nested'`` (the fitted probabilities are not calibrated for
    0.5; the nested threshold is about 0.45). Metadata features only: the connectome is not used.
    """
    return meta_model_spec("adhd", "et", **_BEST_ET_PARAMS["adhd"])


def best_meta_sex_spec() -> ModelSpec:
    """[B] The best metadata-only Sex_F model, as a ModelSpec.

    Elastic-net logistic regression (defaults: C=1, l1_ratio=0.5, saga) on the base metadata block with linear
    preprocessing (median impute, one-hot, standard scaling), no class weights. Justified by row
    ``BEST_META_SEX_EXP_ID`` (E22-lr_en): Sex F1 0.637 +- 0.012, the same as tuned ExtraTrees (E23-et, 0.638 +- 0.004)
    within noise, but with a clearly better ranking of girls versus boys (pooled out-of-fold AUC 0.64 versus 0.57;
    the tuned trees predict 'female' for 97% of children). Use it with ``sample_weight='2x'`` and
    ``threshold='nested'`` (nested threshold about 0.4). Metadata carries little sex signal (AUC 0.64), so expect the
    connectome models to do the real work for this target.
    """
    return meta_model_spec("sex", "lr_en")
