"""[B] Ensembling: soft voting, stacking and the 4-class model (metadata-only versions in Phase 1).

SWPipeline         wraps a fold-safe Pipeline so it exposes ``fit(X, y, sample_weight)``; this lets sklearn's
                   VotingClassifier / StackingClassifier hand the 2x weights to every member.
diverse_top        pick the best families for a target, skipping near-duplicates (OOF correlation >= max_corr)
voting_spec        E24: soft voting over the chosen families (equal weights)
stacking_spec      E25: StackingClassifier, cv=5, LogisticRegression meta-learner
four_class_cv      E30: multiclass LightGBM on group = 2*ADHD + Sex_F with nested threshold tuning
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src import cv, features, results
from src.config import INNER_SPLITS, N_JOBS, SEED
from src.features import BlockSelector
from src.imbalance import tune_threshold
from src.metrics import sample_weights
from src.models_adhd import META_BLOCKS, meta_model_spec
from src.spec import ModelSpec


class SWPipeline(ClassifierMixin, BaseEstimator):
    """An estimator or Pipeline whose ``fit`` accepts ``sample_weight`` explicitly (a Pipeline routes it to its
    final estimator; a Voting/StackingClassifier receives it as ``sample_weight=``)."""

    def __init__(self, pipeline=None):
        self.pipeline = pipeline

    def fit(self, X, y, sample_weight=None):
        self.pipeline_ = clone(self.pipeline)
        if sample_weight is None:
            self.pipeline_.fit(X, y)
        elif isinstance(self.pipeline_, Pipeline):
            self.pipeline_.fit(X, y, **cv._weight_params(self.pipeline_, np.asarray(sample_weight)))
        else:                                     # e.g. VotingClassifier / StackingClassifier: fit(**fit_params)
            self.pipeline_.fit(X, y, sample_weight=np.asarray(sample_weight))
        self.classes_ = self.pipeline_.classes_
        return self

    def predict_proba(self, X):
        return self.pipeline_.predict_proba(X)

    def predict(self, X):
        return self.pipeline_.predict(X)


def diverse_top(summary: pd.DataFrame, corr: pd.DataFrame, col: str, k: int = 5, max_corr: float = 0.98) -> list[str]:
    """Best ``k`` families by ``summary[col]`` (e.g. mean F1), skipping any whose OOF-probability correlation
    with an already chosen family is >= max_corr."""
    chosen: list[str] = []
    for m in summary[col].sort_values(ascending=False).index:
        if all(corr.loc[m, c] < max_corr for c in chosen):
            chosen.append(m)
        if len(chosen) == k:
            break
    return chosen


def _members(target: str, families, params: dict | None = None, **spec_kw):
    """[(name, SWPipeline)] for each family: the family spec's pipeline without its BlockSelector."""
    params = params or {}
    out = []
    for fam in families:
        spec = meta_model_spec(target, fam, **spec_kw, **params.get(fam, {}))
        out.append((fam, SWPipeline(Pipeline(spec.fresh().steps[1:]))))
    return out


def voting_spec(target: str, families, params: dict | None = None, **spec_kw) -> ModelSpec:
    """E24: soft-voting ensemble of ``families`` (equal weights) on the metadata. ``params``: {family: kwargs}."""
    fams = list(families)

    def make():
        return Pipeline([("blocks", BlockSelector(META_BLOCKS)),
                         ("model", SWPipeline(VotingClassifier(_members(target, fams, params, **spec_kw), voting="soft")))])
    return ModelSpec(f"{target}-vote-{'+'.join(fams)}", list(META_BLOCKS), make,
                     notes=f"soft voting over {fams} (equal weights), metadata only")


def stacking_spec(target: str, families, params: dict | None = None, **spec_kw) -> ModelSpec:
    """E25: StackingClassifier (cv=5, LogisticRegression meta-learner on the members' probabilities)."""
    fams = list(families)

    def make():
        stack = SWPipeline(StackingClassifier(_members(target, fams, params, **spec_kw),
                                   final_estimator=LogisticRegression(max_iter=1000, random_state=SEED),
                                   cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                   stack_method="predict_proba", n_jobs=None))
        return Pipeline([("blocks", BlockSelector(META_BLOCKS)), ("model", stack)])
    return ModelSpec(f"{target}-stack-{'+'.join(fams)}", list(META_BLOCKS), make,
                     notes=f"StackingClassifier(cv=5, LogisticRegression) over {fams}, metadata only")


# --------------------------------------------------------------------------------------
# E30: joint 4-class model
# --------------------------------------------------------------------------------------
def _four_class_pipeline(**lgbm_params):
    from lightgbm import LGBMClassifier
    from src.preprocessing import make_meta_pipeline
    return Pipeline([("blocks", BlockSelector(META_BLOCKS)), ("meta", make_meta_pipeline(kind="tree")),
                     ("model", LGBMClassifier(**{"random_state": SEED, "n_jobs": N_JOBS, "deterministic": True,
                                                 "force_row_wise": True, "verbose": -1, **lgbm_params}))])


def _four_class_probs(X_tr, g_tr, w_tr, X_te, **lgbm_params):
    """(P(ADHD), P(female)) for X_te from a multiclass model: P(2)+P(3) and P(1)+P(3)."""
    est = _four_class_pipeline(**lgbm_params).fit(X_tr, g_tr, model__sample_weight=w_tr)
    P = est.predict_proba(X_te)
    return P[:, 2] + P[:, 3], P[:, 1] + P[:, 3]


def four_class_cv(exp_id: str = "E30-4class", description: str = "Joint 4-class LightGBM on 2*ADHD+Sex_F "
                  "(female-ADHD 2x), P(ADHD)=P2+P3, P(female)=P1+P3, nested thresholds", overwrite: bool = False,
                  **lgbm_params) -> dict:
    """Custom runner: same folds, 2x weights and nested threshold logic as run_cv, one multiclass model."""
    X = features.load_features(META_BLOCKS)
    ya, ys = (s.to_numpy(dtype=int) for s in features.get_labels(X.index))
    folds = features.get_folds(X.index)
    g = cv.joint_group(ya, ys)
    fold_rows, oof_parts = [], []
    for tr, va in cv.iter_folds(X.index, folds):
        t0 = time.time()
        k = int(folds.loc[X.index[va[0]]])
        X_tr, X_va, w = X.iloc[tr], X.iloc[va], sample_weights(ya[tr], ys[tr])
        p_a_in, p_s_in = np.full(len(tr), np.nan), np.full(len(tr), np.nan)
        for itr, iva in StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=SEED).split(np.zeros(len(tr)), g[tr]):
            p_a_in[iva], p_s_in[iva] = _four_class_probs(X_tr.iloc[itr], g[tr][itr], w[itr], X_tr.iloc[iva],
                                                         **lgbm_params)
        t_a, t_s = tune_threshold(ya[tr], p_a_in, w)[0], tune_threshold(ys[tr], p_s_in, w)[0]
        p_a, p_s = _four_class_probs(X_tr, g[tr], w, X_va, **lgbm_params)
        fold_rows.append(results.fold_metrics(ya[va], ys[va], p_a, p_s, t_a, t_s, fit_seconds=time.time() - t0,
                                              fold=k, n_train=len(tr), n_valid=len(va)))
        oof_parts.append(pd.DataFrame({"participant_id": X.index[va], "fold": k, "p_adhd": p_a, "p_sex": p_s,
                                       "pred_adhd": (p_a >= t_a).astype(int), "pred_sex": (p_s >= t_s).astype(int)}))
    oof = pd.concat(oof_parts, ignore_index=True).sort_values("participant_id", ignore_index=True)
    spec = {"name": "lgbm-4class", "blocks": list(META_BLOCKS),
            "notes": "multiclass LightGBM on group=2*ADHD+Sex_F; female-ADHD weight 2"}
    row = results.make_row(exp_id, "B", "both", description, fold_rows, specs={"adhd": spec, "sex": spec},
                           settings={"sample_weight": "2x", "threshold": "nested", "inner_splits": INNER_SPLITS,
                                     "n_train_dev": len(X), "lgbm_params": lgbm_params})
    results.save_row(row, overwrite)
    results.save_oof(exp_id, oof, overwrite)
    return row


# --------------------------------------------------------------------------------------
# Hand-off stubs (Person A). Replace the bodies; keep the names and signatures.
# --------------------------------------------------------------------------------------
#: exp_id under which the final model's row and OOF file are saved.
FINAL_EXP_ID = "FINAL"


def final_specs(use_weights: bool = True, threshold: str = "nested", use_connectome: bool = True,
                use_chain: bool = True, use_ensemble: bool = True):
    """[B] The final (spec_adhd, spec_sex) pair, with the switches used for the ablation table."""
    raise NotImplementedError("B has not delivered this yet")
