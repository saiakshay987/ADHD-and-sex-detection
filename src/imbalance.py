"""[B] Class imbalance and the 2x female-ADHD weight (techniques H1-H4, H6, H7).

Technique map
-------------
H1  joint 4-group stratification ...... src.cv.make_holdout / make_folds (re-exported: joint_group)
H2  sample_weights .................... src.metrics.sample_weights (re-exported)
H3  balanced_class_weights, scale_pos_weight  computed per training fold (FITTED-style helpers)
H4  tune_threshold, nested_threshold, tune_joint_thresholds
H6  make_undersampling_pipeline, make_easy_ensemble, make_balanced_rf  (imblearn)
H7  make_smote_pipeline (SMOTE / ADASYN inside imblearn.pipeline.Pipeline only)
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.utils.class_weight import compute_class_weight

from src.config import N_JOBS, SEED
from src.cv import joint_group  # noqa: F401  (H1 re-export)
from src.metrics import project_score, sample_weights, weighted_f1  # noqa: F401  (H2 re-export)

THRESHOLD_GRID = np.round(np.arange(0.20, 0.80 + 1e-9, 0.01), 2)


# --------------------------------------------------------------------------------------
# H3: class weights
# --------------------------------------------------------------------------------------
def balanced_class_weights(y) -> dict:
    """H3. sklearn 'balanced' weights n / (n_classes * n_c), from the training-fold labels only."""
    y = np.asarray(y)
    classes = np.unique(y)
    return dict(zip(classes.tolist(), compute_class_weight("balanced", classes=classes, y=y)))


def scale_pos_weight(y, sample_weight=None) -> float:
    """H3. (weighted) negatives / positives in the training fold, for LightGBM / XGBoost."""
    y = np.asarray(y)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    return float(w[y == 0].sum() / w[y == 1].sum())


def combined_weights(y_target, y_adhd, y_sex, balance: bool = True) -> np.ndarray:
    """H2 x H3. Metric weights (2x female-ADHD) times balanced class weights of ``y_target``."""
    w = sample_weights(y_adhd, y_sex)
    if balance:
        cw = balanced_class_weights(y_target)
        w = w * np.vectorize(cw.get)(np.asarray(y_target))
    return w


# --------------------------------------------------------------------------------------
# H4: thresholds
# --------------------------------------------------------------------------------------
def tune_threshold(y, proba, weights=None, grid=THRESHOLD_GRID) -> tuple[float, float]:
    """H4. Threshold in ``grid`` (0.20..0.80 step 0.01) maximising the weighted F1.

    Returns (best_threshold, best_f1). Ties are broken toward the threshold closest to 0.5.
    Use only on out-of-fold predictions from training data, never on the validation fold.
    """
    y, proba = np.asarray(y), np.asarray(proba, dtype=float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    scores = np.array([weighted_f1(y, (proba >= t).astype(int), w) for t in grid])
    best = np.flatnonzero(np.isclose(scores, scores.max()))
    i = best[np.argmin(np.abs(np.asarray(grid)[best] - 0.5))]
    return float(grid[i]), float(scores[i])


def nested_threshold(estimator, X, y, weights=None, outer_cv=None, inner_splits: int = 5,
                     fit_weights: bool = False, grid=THRESHOLD_GRID, seed: int = SEED) -> dict:
    """H4. Threshold tuning without touching the evaluated rows.

    For each outer split (train, valid): inner out-of-fold probabilities are produced on the
    outer *training* rows only (StratifiedKFold(inner_splits)), the threshold is tuned on them,
    then the estimator is refit on all outer training rows and applied to the outer validation
    rows with that threshold.

    outer_cv : iterable of (train_pos, valid_pos), e.g. list(src.cv.iter_folds(X.index)).
    weights : metric weights (sample_weights); used for tuning, and for fitting if fit_weights.
    Returns {'thresholds': [...], 'oof_proba': array, 'oof_pred': array}.
    """
    X = X if hasattr(X, "iloc") else np.asarray(X)
    y = np.asarray(y)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    take = (lambda A, i: A.iloc[i]) if hasattr(X, "iloc") else (lambda A, i: A[i])
    if outer_cv is None:
        outer_cv = StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)
    oof_p, oof_lab, ths = np.full(len(y), np.nan), np.full(len(y), -1), []
    for tr, va in outer_cv:
        inner = StratifiedKFold(inner_splits, shuffle=True, random_state=seed)
        params = {"sample_weight": w[tr]} if fit_weights else None
        p_in = cross_val_predict(clone(estimator), take(X, tr), y[tr], cv=inner,
                                 method="predict_proba", params=params)[:, 1]
        t, _ = tune_threshold(y[tr], p_in, w[tr], grid)
        est = clone(estimator)
        est.fit(take(X, tr), y[tr], **({"sample_weight": w[tr]} if fit_weights else {}))
        oof_p[va] = est.predict_proba(take(X, va))[:, 1]
        oof_lab[va] = (oof_p[va] >= t).astype(int)
        ths.append(t)
    return {"thresholds": ths, "oof_proba": oof_p, "oof_pred": oof_lab}


def tune_joint_thresholds(y_adhd, y_sex, p_adhd, p_sex, grid=THRESHOLD_GRID) -> tuple[float, float, float]:
    """H4. Search (t_adhd, t_sex) pairs on the grid maximising project_score.

    The two F1 terms share weights but are otherwise independent, so the joint optimum is found
    by tuning each threshold under the shared weights; the full grid is still evaluated for the
    returned score. Returns (t_adhd, t_sex, best_score).
    """
    w = sample_weights(y_adhd, y_sex)
    fa = np.array([weighted_f1(y_adhd, (np.asarray(p_adhd) >= t).astype(int), w) for t in grid])
    fs = np.array([weighted_f1(y_sex, (np.asarray(p_sex) >= t).astype(int), w) for t in grid])
    S = (fa[:, None] + fs[None, :]) / 2               # full (t_adhd, t_sex) grid
    i, j = np.unravel_index(np.argmax(S), S.shape)
    return float(grid[i]), float(grid[j]), float(S[i, j])


# --------------------------------------------------------------------------------------
# H6: resampling
# --------------------------------------------------------------------------------------
def make_undersampling_pipeline(estimator, preprocess=None, seed: int = SEED):
    """H6. imblearn Pipeline: [preprocess ->] RandomUnderSampler -> estimator.

    Resampling happens only when the pipeline is fit (training fold); predict/transform never
    resample, so validation rows are untouched.
    """
    from imblearn.pipeline import Pipeline
    from imblearn.under_sampling import RandomUnderSampler
    steps = ([("pre", preprocess)] if preprocess is not None else []) + [
        ("under", RandomUnderSampler(random_state=seed)), ("model", estimator)]
    return Pipeline(steps)


def make_easy_ensemble(n_estimators: int = 10, estimator=None, seed: int = SEED):
    """H6. EasyEnsembleClassifier: AdaBoost learners, each on a balanced random under-sample."""
    from imblearn.ensemble import EasyEnsembleClassifier
    return EasyEnsembleClassifier(n_estimators=n_estimators, estimator=estimator, random_state=seed, n_jobs=N_JOBS)


def make_balanced_rf(n_estimators: int = 500, seed: int = SEED, **kw):
    """H6. BalancedRandomForestClassifier: each tree sees a balanced bootstrap."""
    from imblearn.ensemble import BalancedRandomForestClassifier
    return BalancedRandomForestClassifier(n_estimators=n_estimators, sampling_strategy="all",
                                          replacement=True, bootstrap=False, random_state=seed,
                                          n_jobs=N_JOBS, **kw)


# --------------------------------------------------------------------------------------
# H7: synthetic oversampling
# --------------------------------------------------------------------------------------
def make_smote_pipeline(estimator, preprocess=None, method: str = "smote", k_neighbors: int = 5,
                        seed: int = SEED):
    """H7. imblearn Pipeline: [preprocess ->] SMOTE | ADASYN -> estimator.

    WARNING: only use SMOTE/ADASYN on a reduced feature set (metadata, or connectome features
    after PCA/selection). Interpolating between neighbours in the raw 19,900-edge space is
    meaningless (distances concentrate) and very slow. Always inside imblearn's Pipeline so
    synthetic children are created from the training fold only, never from validation rows.
    ``preprocess`` must output no NaN (SMOTE cannot interpolate missing values).
    """
    from imblearn.over_sampling import ADASYN, SMOTE
    from imblearn.pipeline import Pipeline
    if method == "smote":
        sampler = SMOTE(k_neighbors=k_neighbors, random_state=seed)
    elif method == "adasyn":
        sampler = ADASYN(n_neighbors=k_neighbors, random_state=seed)
    else:
        raise ValueError("method must be 'smote' or 'adasyn'")
    steps = ([("pre", preprocess)] if preprocess is not None else []) + [
        ("oversample", sampler), ("model", estimator)]
    return Pipeline(steps)
