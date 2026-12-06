"""[B] Ensembling: soft voting, stacking and the 4-class model (metadata-only versions in Phase 1).

SWPipeline         wraps a fold-safe Pipeline so it exposes ``fit(X, y, sample_weight)``; this lets sklearn's
                   VotingClassifier / StackingClassifier hand the 2x weights to every member.
diverse_top        pick the best families for a target, skipping near-duplicates (OOF correlation >= max_corr)
voting_spec        E24: soft voting over the chosen families (equal weights)
stacking_spec      E25: StackingClassifier, cv=5, LogisticRegression meta-learner
four_class_cv      E30: multiclass LightGBM on group = 2*ADHD + Sex_F with nested threshold tuning
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src import cv, features, models_adhd, models_sex, results
from src.config import ID_COL, INNER_SPLITS, N_JOBS, RESULTS_DIR, SEED
from src.features import BlockSelector
from src.imbalance import THRESHOLD_GRID, tune_joint_thresholds, tune_threshold
from src.metrics import sample_weights
from src.models_adhd import META_BLOCKS, meta_model_spec
from src.spec import ModelSpec


def peak_memory_mb() -> float:
    """Peak resident memory of this process in MB: ``resource.getrusage`` where it exists (Linux, macOS), else the
    Windows peak working set from psutil."""
    try:
        import resource
        import sys
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # kB on Linux, bytes on macOS
        return float(peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024)
    except ImportError:
        import psutil
        return float(psutil.Process().memory_info().peak_wset / (1024 * 1024))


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
# Phase 2: chain, fusion specs, voting, the final model
# --------------------------------------------------------------------------------------
def _inner_splits(ya, ys):
    """The inner folds of every threshold / chain pass: StratifiedKFold(INNER_SPLITS, SEED) on the joint label,
    the same splits as cv._inner_thresholds, so cached fits are shared with run_cv rows."""
    return list(StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=SEED)
                .split(np.zeros(len(ya)), cv.joint_group(ya, ys)))


def _split_pipeline(est):
    """(unfitted preprocessing Pipeline, final estimator) of a spec pipeline whose last step is the model."""
    if not isinstance(est, Pipeline) or len(est.steps) < 2:
        raise TypeError("expected a Pipeline with at least one preprocessing step before the model")
    return Pipeline(est.steps[:-1]), est.steps[-1][1]


def _fit_weighted(est, X, y, w):
    return est.fit(X, y, **({} if w is None else cv._weight_params(est, w)))


class _SigmoidCalibrator:
    """Platt scaling of out-of-fold probabilities: P = sigmoid(a * logit(p) + b), fitted without regularisation.
    A non-positive slope (an uninformative model) would invert the ranking, so it falls back to the identity."""

    def fit(self, p, y):
        z = self._logit(p)
        self.lr_ = LogisticRegression(penalty=None, max_iter=1000).fit(z[:, None], np.asarray(y, dtype=int))
        self.identity_ = bool(self.lr_.coef_[0, 0] <= 0)
        return self

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def transform(self, p):
        if self.identity_:
            return np.asarray(p, dtype=float)
        return self.lr_.predict_proba(self._logit(p)[:, None])[:, 1]


def _arr(Z):
    return Z.to_numpy() if hasattr(Z, "to_numpy") else np.asarray(Z)


class _Shared:
    """Fast mode: the spec's preprocessing is fitted ONCE on the rows given (no labels are passed to it) and the inner
    folds only refit the final estimator on rows of the transformed matrix. Valid for the specs used here: every
    step before the model (median impute, one-hot, scaling, tangent-space projection with its reference mean) is
    unsupervised, so the validation rows of the OUTER fold never enter. The inner out-of-fold probabilities become
    slightly optimistic because the inner validation rows took part in the unsupervised statistics."""

    def __init__(self, spec, X):
        self.pre, self.final = _split_pipeline(spec.fresh())
        self.Z = _arr(self.pre.fit_transform(X))

    def _fit(self, idx, y, w):
        return _fit_weighted(clone(self.final), self.Z[idx], np.asarray(y)[idx], None if w is None else w[idx])

    def oof(self, y, w, splits):
        p = np.full(len(y), np.nan)
        for itr, iva in splits:
            p[iva] = self._fit(itr, y, w).predict_proba(self.Z[iva])[:, 1]
        return p

    def fitted(self, y, w):
        est = self._fit(np.arange(len(y)), y, w)
        return lambda X: est.predict_proba(_arr(self.pre.transform(X)))[:, 1]


def _target_model(spec, X, y, w, splits, shared: bool):
    """(predict function X -> P(class 1), out-of-fold probabilities or None) for one target. ``splits`` None skips
    the out-of-fold pass. ``shared`` uses the one-preprocessing-fit mode of _Shared."""
    if shared:
        sh = _Shared(spec, X)
        return sh.fitted(y, w), (None if splits is None else sh.oof(y, w, splits))
    oof = None
    if splits is not None:
        oof = np.full(len(y), np.nan)
        for itr, iva in splits:
            oof[iva] = cv._fit_predict(spec, X.iloc[itr], y[itr], X.iloc[iva], None if w is None else w[itr])
    est = _fit_weighted(spec.fresh(), X, y, w)
    return (lambda Xe: est.predict_proba(Xe)[:, 1]), oof


class _ChainAdhd:
    """The ADHD pipeline of ``spec`` (preprocessing -> model) with one extra numeric column appended to the
    preprocessed metadata: the calibrated P(female) of the sex model. Without ``chain`` it is the spec itself."""

    def __init__(self, spec, chain: bool):
        self.spec, self.chain = spec, chain

    def fit(self, X, y, w, chain_col=None):
        est = self.spec.fresh()
        if not self.chain:
            self.est_ = _fit_weighted(est, X, y, w)
            return self
        self.pre_, self.final_ = _split_pipeline(est)
        Z = np.column_stack([np.asarray(self.pre_.fit_transform(X, y), dtype=float), chain_col])
        _fit_weighted(self.final_, Z, y, w)
        return self

    def predict_proba(self, X, chain_col=None):
        if not self.chain:
            return self.est_.predict_proba(X)[:, 1]
        Z = np.column_stack([np.asarray(self.pre_.transform(X), dtype=float), chain_col])
        return self.final_.predict_proba(Z)[:, 1]


class FinalModel:
    """Both targets, fold-safe, fitted on the rows given to ``fit`` and nothing else.

    spec_adhd, spec_sex : ModelSpec (fitted fresh). use_chain : append the calibrated P(female) of the sex model as
    one extra numeric feature of the ADHD model (the spec must be a preprocessing -> model Pipeline).
    use_weights : fit with the 2x female-ADHD weights (thresholds are always tuned with the metric weights).
    threshold : 'fixed' (0.5), 'nested' (per target) or 'joint' (the pair maximising the project score), tuned on
    inner out-of-fold probabilities of the training rows. fast : see ``_Shared``.

    fit:
      a. inner StratifiedKFold(INNER_SPLITS, SEED) on the joint label gives out-of-fold P(female) with the sex
         model. That ONE pass gives (i) the sex threshold, (ii) the sigmoid calibrator fitted on those
         probabilities and (iii) the chain feature of the training rows.
      b. the sex model is fitted on all rows; at predict time its calibrated P(female) is the chain feature.
         The true sex label is never a feature.
      c. the ADHD model is fitted on the rows with the chain column; its threshold comes from inner folds on the
         same rows that REUSE the step-a chain feature as given. Approximation: the chain feature of an inner-
         training row came from a sex model that had seen the inner-validation rows (labels of sex, not of ADHD),
         a small optimistic bias of the ADHD threshold only; the outer validation rows are never involved.
    """

    def __init__(self, spec_adhd, spec_sex, use_chain: bool = False, use_weights: bool = True,
                 threshold: str = "nested", fast: bool = False):
        if threshold not in cv.THRESHOLD_MODES:
            raise ValueError(f"threshold must be one of {cv.THRESHOLD_MODES}")
        self.spec_adhd, self.spec_sex = spec_adhd, spec_sex
        self.use_chain, self.use_weights, self.threshold, self.fast = use_chain, use_weights, threshold, fast

    def fit(self, X, y_adhd, y_sex):
        ya, ys = np.asarray(y_adhd, dtype=int), np.asarray(y_sex, dtype=int)
        w_metric = sample_weights(ya, ys)
        w = w_metric if self.use_weights else None
        tuned = self.threshold != "fixed"
        splits = _inner_splits(ya, ys) if (tuned or self.use_chain) else None
        self.sex_proba_, p_s_in = _target_model(self.spec_sex, X, ys, w, splits, self.fast)
        if self.use_chain:
            self.calibrator_ = _SigmoidCalibrator().fit(p_s_in, ys)
            chain_in = self.calibrator_.transform(p_s_in)
        else:
            chain_in = None
        self.adhd_ = _ChainAdhd(self.spec_adhd, self.use_chain).fit(
            X, ya, w, chain_in)
        p_a_in = None
        if tuned:
            p_a_in = np.full(len(ya), np.nan)
            for itr, iva in splits:
                m = _ChainAdhd(self.spec_adhd, self.use_chain).fit(
                    X.iloc[itr], ya[itr], None if w is None else w[itr], None if chain_in is None else chain_in[itr])
                p_a_in[iva] = m.predict_proba(X.iloc[iva], None if chain_in is None else chain_in[iva])
        if self.threshold == "fixed":
            self.t_adhd_, self.t_sex_ = 0.5, 0.5
        elif self.threshold == "joint":
            self.t_adhd_, self.t_sex_, _ = tune_joint_thresholds(ya, ys, p_a_in, p_s_in)
        else:
            self.t_adhd_ = tune_threshold(ya, p_a_in, w_metric)[0]
            self.t_sex_ = tune_threshold(ys, p_s_in, w_metric)[0]
        # inner out-of-fold probabilities of the training rows (what the thresholds were tuned on); None if fixed
        self.oof_ = (pd.DataFrame({"p_adhd": p_a_in, "p_sex": p_s_in}, index=X.index) if tuned else None)
        return self

    def predict(self, X) -> pd.DataFrame:
        """p_adhd, p_sex, pred_adhd, pred_sex for the rows of X (a combined feature frame)."""
        p_s = self.sex_proba_(X)
        chain = self.calibrator_.transform(p_s) if self.use_chain else None
        p_a = self.adhd_.predict_proba(X, chain)
        return pd.DataFrame({"p_adhd": p_a, "p_sex": p_s, "pred_adhd": (p_a >= self.t_adhd_).astype(int),
                             "pred_sex": (p_s >= self.t_sex_).astype(int)}, index=X.index)


def cross_validate_final(X, y_adhd, y_sex, folds, make_model, train_fraction: float = 1.0, verbose: bool = False):
    """Fold loop of every custom row: ``make_model()`` returns a fresh FinalModel; it is fitted on the training rows
    of each fold only (optionally a stratified ``train_fraction`` of them) and scored on the validation rows.
    Returns (per-fold metric dicts, OOF frame)."""
    ya, ys = np.asarray(y_adhd, dtype=int), np.asarray(y_sex, dtype=int)
    fold_rows, parts = [], []
    for tr, va in cv.iter_folds(X.index, folds):
        t0 = time.time()
        k = int(folds.loc[X.index[va[0]]])
        if train_fraction < 1.0:
            tr, _ = train_test_split(tr, train_size=train_fraction, stratify=cv.joint_group(ya[tr], ys[tr]),
                                     random_state=SEED + k)
            tr = np.sort(tr)
        m = make_model().fit(X.iloc[tr], ya[tr], ys[tr])
        out = m.predict(X.iloc[va])
        fm = results.fold_metrics(ya[va], ys[va], out["p_adhd"], out["p_sex"], m.t_adhd_, m.t_sex_,
                                  fit_seconds=time.time() - t0, fold=k, n_train=len(tr), n_valid=len(va),
                                  pred_female_rate=float(out["pred_sex"].mean()),
                                  sex_threshold_at_floor=bool(m.t_sex_ <= THRESHOLD_GRID[0] + 1e-9))
        fold_rows.append(fm)
        parts.append(pd.DataFrame({ID_COL: X.index[va], "fold": k, **out.reset_index(drop=True).to_dict("series")}))
        if verbose:
            print(f"  fold {k}: ADHD F1 {fm['f1_adhd']:.3f}  Sex F1 {fm['f1_sex']:.3f}  score {fm['score']:.3f}  "
                  f"t=({m.t_adhd_:.2f}, {m.t_sex_:.2f})  ({fm['fit_seconds']:.0f} s)", flush=True)
    oof = pd.concat(parts, ignore_index=True).sort_values(ID_COL, ignore_index=True)
    return fold_rows, oof


def chain_cv(exp_id: str, description: str, use_chain: bool, spec_adhd: ModelSpec | None = None,
             spec_sex: ModelSpec | None = None, overwrite: bool = False, verbose: bool = True) -> dict:
    """E19: the sex -> ADHD chain as a custom runner (same folds, 2x weights, nested thresholds as run_cv).
    ``use_chain=False`` is the identical runner without the chain column (E19-nochain). Saves the standard row."""
    spec_adhd = spec_adhd or models_adhd.best_adhd_spec()
    spec_sex = spec_sex or models_sex.best_sex_spec()
    results.assert_free(exp_id, overwrite)
    t0 = time.time()
    blocks = list(dict.fromkeys([*spec_adhd.blocks, *spec_sex.blocks]))
    X = features.load_features(blocks)
    ya, ys = features.get_labels(X.index)
    folds = features.get_folds(X.index)
    fold_rows, oof = cross_validate_final(
        X, ya, ys, folds, lambda: FinalModel(spec_adhd, spec_sex, use_chain=use_chain, use_weights=True,
                                             threshold="nested"), verbose=verbose)
    row = results.make_row(exp_id, "B", "both", description, fold_rows,
                           specs={"adhd": spec_adhd.describe(), "sex": spec_sex.describe()},
                           settings={"sample_weight": "2x", "threshold": "nested", "inner_splits": INNER_SPLITS,
                                     "chain": use_chain, "n_train_dev": len(X),
                                     "elapsed_seconds": round(time.time() - t0, 1)})
    results.save_row(row, overwrite)
    results.save_oof(exp_id, oof, overwrite)
    return row


# --------------------------------------------------------------------------------------
# Fusion and voting specs
# --------------------------------------------------------------------------------------
def fused_adhd_spec(kind: str, weight: float = 0.9) -> ModelSpec:
    """ADHD model that uses the connectome as well as the metadata (A's request, item 4).

    'early'  models_sex.conn_spec('adhd', 'tangent', 'lr', with_meta=True, shrinkage=0.2, C=0.01): metadata and
             tangent-space connectome in one logistic regression. Evaluated as row E19-fused-early
             (ADHD F1 0.848 +- 0.006: worse than metadata alone, 0.885).
    'late'   models_sex.late_fusion_spec('adhd', weight, meta=best_adhd_spec(), conn=best_connectome_spec('adhd')):
             weight * P(tuned ExtraTrees on metadata) + (1 - weight) * P(connectome logistic regression).
             ``weight`` was chosen from {0.5, 0.8, 0.9} by the cheap comparison in experiments/B/E19_fused.py
             (results/B_E19_late_weight.csv: 0.9 best). Evaluated as row E19-fused-late (ADHD F1 0.886 +- 0.013, a tie
             with the metadata-only 0.885 +- 0.011).
    """
    if kind == "early":
        return models_sex.conn_spec("adhd", "tangent", "lr", with_meta=True, shrinkage=0.2, C=0.01)
    if kind == "late":
        return models_sex.late_fusion_spec("adhd", weight=weight, meta=models_adhd.best_adhd_spec(),
                                           conn=models_sex.best_connectome_spec("adhd"))
    raise ValueError("kind must be 'early' or 'late'")


def soft_vote_spec(name: str, specs, weights=None, notes: str = "") -> ModelSpec:
    """Soft vote over ModelSpecs (equal weights unless ``weights``), built on models_sex.LateFusionClassifier,
    which already takes N members, fits each on its own columns and routes sample_weight to every member."""
    specs = list(specs)
    blocks = sorted(dict.fromkeys(b for s in specs for b in s.blocks), key=lambda b: b != "meta_clean")

    def make():
        members = [(f"m{i}", *models_sex._sub_model(s)) for i, s in enumerate(specs)]
        return Pipeline([("blocks", BlockSelector(blocks)),
                         ("model", models_sex.LateFusionClassifier(members, weights=weights))])
    return ModelSpec(name, blocks, make, notes=notes or f"soft vote over {[s.name for s in specs]}")


def _b_choices() -> dict:
    p = RESULTS_DIR / "B_choices.json"
    return json.loads(p.read_text()) if p.exists() else {}


def voting_members(target: str, n: int, fused: ModelSpec | None = None) -> list[ModelSpec]:
    """The top-``n`` diverse metadata families of results/B_choices.json (zoo defaults, except that ``et`` is the
    tuned best_adhd_spec() for ADHD and ``lr_en`` the delivered best_meta_sex_spec() for Sex), plus ``fused``."""
    fams = _b_choices()["ensemble_families"][target][:n]
    out = []
    for f in fams:
        if target == "adhd" and f == "et":
            out.append(models_adhd.best_adhd_spec())
        elif target == "sex" and f == "lr_en":
            out.append(models_adhd.best_meta_sex_spec())
        else:
            out.append(models_adhd.meta_model_spec(target, f))
    return out + ([fused] if fused is not None else [])


def e24_full_specs(n_adhd: int = 3, fused_adhd: ModelSpec | None = None, n_sex_meta: int = 1):
    """E24-full: (ADHD vote of the top ``n_adhd`` metadata families [+ ``fused_adhd``], Sex vote of
    best_sex_spec() + the top ``n_sex_meta`` metadata Sex families)."""
    a = voting_members("adhd", n_adhd, fused_adhd)
    s = [models_sex.best_sex_spec(), *voting_members("sex", n_sex_meta)]
    return (soft_vote_spec("adhd-vote-" + "+".join(m.name for m in a), a),
            soft_vote_spec("sex-vote-" + "+".join(m.name for m in s), s))


# --------------------------------------------------------------------------------------
# Hand-off (Person A): the frozen final model
# --------------------------------------------------------------------------------------
#: exp_id under which the final model's row and OOF file are saved.
FINAL_EXP_ID = "FINAL"

#: The configuration chosen in Step 4 (results/B_phase2_freeze.md, results/FINAL_CONFIG.json).
#: adhd: 'et' (best_adhd_spec) | 'fused-early' | 'fused-late' | 'vote'; sex: 'tangent' (best_sex_spec) | 'late' | 'vote'.
FINAL_CHOICE = {"adhd": "et", "sex": "tangent", "chain": False, "late_weight": 0.9, "vote_fused": None}


def _resolve(use_connectome: bool, use_chain: bool, use_ensemble: bool, quiet: bool = False):
    """(spec_adhd, spec_sex, chain, notes): the final specs after applying the switches."""
    notes = []
    kind_a, kind_s, chain = FINAL_CHOICE["adhd"], FINAL_CHOICE["sex"], FINAL_CHOICE["chain"]
    if not use_ensemble and (kind_a == "vote" or kind_s == "vote"):
        kind_a = "et" if kind_a == "vote" else kind_a
        kind_s = "tangent" if kind_s == "vote" else kind_s
        notes.append("use_ensemble=False: single models (best_adhd_spec / best_sex_spec) instead of the soft votes")
    if not use_connectome:
        if kind_s != "meta":
            notes.append("use_connectome=False: Sex uses best_meta_sex_spec (metadata only)")
        if kind_a in ("fused-early", "fused-late"):
            notes.append("use_connectome=False: ADHD uses best_adhd_spec (no fused connectome model)")
            kind_a = "et"
        kind_s = "meta"
    if use_chain and not chain:
        notes.append("use_chain=True but the final configuration has no chain: ignored")
    chain = bool(chain and use_chain)
    if chain and kind_a != "et":
        notes.append("the chain needs the single ExtraTrees ADHD pipeline: ignored")
        chain = False

    fused_vote = None
    if kind_a == "et":
        spec_a = models_adhd.best_adhd_spec()
    elif kind_a == "fused-early":
        spec_a = fused_adhd_spec("early")
    elif kind_a == "fused-late":
        spec_a = fused_adhd_spec("late", FINAL_CHOICE["late_weight"])
    elif kind_a == "vote":
        fv = FINAL_CHOICE["vote_fused"] if use_connectome else None
        fused_vote = None if fv is None else fused_adhd_spec(fv, FINAL_CHOICE["late_weight"])
        spec_a = e24_full_specs(3, fused_vote, 1)[0]
    else:
        raise ValueError(f"unknown FINAL_CHOICE adhd={kind_a!r}")
    if kind_s == "tangent":
        spec_s = models_sex.best_sex_spec()
    elif kind_s == "late":
        spec_s = models_sex.late_fusion_spec("sex")
    elif kind_s == "vote":
        spec_s = e24_full_specs(3, None, 1)[1]
    elif kind_s == "meta":
        spec_s = models_adhd.best_meta_sex_spec()
    else:
        raise ValueError(f"unknown FINAL_CHOICE sex={kind_s!r}")
    if notes and not quiet:
        print("final_specs: " + "; ".join(notes))
    return spec_a, spec_s, chain, notes


def final_specs(use_weights: bool = True, threshold: str = "nested", use_connectome: bool = True,
                use_chain: bool = True, use_ensemble: bool = True):
    """[B] The final (spec_adhd, spec_sex) pair, with the switches used for the ablation table.

    ``use_weights`` and ``threshold`` act on how the specs are fitted (run_final / fit_final), not on the specs,
    and ``use_chain`` adds a column to the ADHD model inside FinalModel; none of the three changes the specs.
    ``use_connectome=False`` returns the metadata-only models, ``use_ensemble=False`` the single models. One line
    is printed when a switch has to fall back.
    """
    spec_a, spec_s, _, _ = _resolve(use_connectome, use_chain, use_ensemble)
    return spec_a, spec_s


def final_blocks(use_connectome: bool = True, use_chain: bool = True, use_ensemble: bool = True) -> list[str]:
    """Feature blocks the final model needs (what to pass to load_features / load_holdout)."""
    a, s, _, _ = _resolve(use_connectome, use_chain, use_ensemble, quiet=True)
    return sorted(dict.fromkeys([*a.blocks, *s.blocks]), key=lambda b: b != "meta_clean")


def _final_model(spec_a, spec_s, chain, use_weights, threshold, fast):
    return FinalModel(spec_a, spec_s, use_chain=chain, use_weights=use_weights, threshold=threshold, fast=fast)


def _labels(X, labels):
    if labels is None:
        ya, ys = features.get_labels(X.index)
        return ya.to_numpy(dtype=int), ys.to_numpy(dtype=int)
    ya, ys = labels
    out = []
    for y in (ya, ys):
        y = y.reindex(X.index) if isinstance(y, pd.Series) else pd.Series(np.asarray(y), index=X.index)
        out.append(y.to_numpy(dtype=int))
    return out[0], out[1]


def run_final(exp_id: str = FINAL_EXP_ID, folds=None, train_fraction: float = 1.0, labels=None, save: bool = True,
              use_weights: bool = True, threshold: str = "nested", use_connectome: bool = True,
              use_chain: bool = True, use_ensemble: bool = True, fast: bool = False, *, overwrite: bool = False,
              verbose: bool = True, X: pd.DataFrame | None = None, description: str | None = None) -> dict:
    """[B] Cross-validate the final model on the train-dev children and (optionally) save the standard row.

    folds : Series fold id per child (default: the 5 shared folds); any grouping works (repeated CV, leave-one-site-out).
    train_fraction : stratified fraction of each TRAINING split actually used (learning curves); validation rows
        are untouched. labels : (y_adhd, y_sex) used for fitting, thresholds AND scoring (permutation tests).
    use_weights / threshold / use_connectome / use_chain / use_ensemble : the switches of final_specs.
    fast : lighter mode for permutation tests and learning curves: the sex model's preprocessing (including the
        tangent-space reference mean) is fitted once per outer fold, WITHOUT labels, and the inner folds only refit
        the logistic regression (see _Shared). The outer-fold probabilities are identical to the full run; only
        the thresholds come from the shared inner pass. With C_CACHE_DIR set, the labels-free fit is cached, so a
        permutation of the labels costs about 1-2 minutes after the first run (results/B_phase2_freeze.md). X : optional pre-loaded feature frame of train-dev children.

    Every fit sees training rows only: within an outer fold the model is refitted from scratch, and the inner folds
    (thresholds, chain feature) are drawn from the training rows of that fold.
    Returns {'folds': per-fold metric dicts, 'oof': OOF frame, 'row': Table 1 row, 'mean', 'sd', 'seconds',
    'peak_mb', 'notes'}.
    """
    if save:
        results.check_exp_id(exp_id)
        results.assert_free(exp_id, overwrite)
    spec_a, spec_s, chain, notes = _resolve(use_connectome, use_chain, use_ensemble)
    t0 = time.time()
    if X is None:
        X = features.load_features(sorted(dict.fromkeys([*spec_a.blocks, *spec_s.blocks]), key=lambda b: b != "meta_clean"))
    ya, ys = _labels(X, labels)
    folds = features.get_folds(X.index) if folds is None else folds
    fold_rows, oof = cross_validate_final(
        X, ya, ys, folds, lambda: _final_model(spec_a, spec_s, chain, use_weights, threshold, fast),
        train_fraction=train_fraction, verbose=verbose)
    desc = description or (f"FINAL model (ADHD {spec_a.name}{' + chain' if chain else ''}; Sex {spec_s.name}; "
                           f"2x={use_weights}, threshold={threshold})")
    elapsed, peak = time.time() - t0, peak_memory_mb()
    row = results.make_row(exp_id, "B", "both", desc, fold_rows,
                           specs={"adhd": spec_a.describe(), "sex": spec_s.describe()},
                           settings={"sample_weight": "2x" if use_weights else "none", "threshold": threshold,
                                     "inner_splits": INNER_SPLITS if threshold != "fixed" else None,
                                     "chain": chain, "use_connectome": use_connectome, "use_ensemble": use_ensemble,
                                     "fast": fast, "train_fraction": train_fraction,
                                     "labels_overridden": labels is not None, "n_train_dev": len(X),
                                     "elapsed_seconds": round(elapsed, 1), "peak_memory_mb": round(peak, 1),
                                     "notes": notes})
    if save:
        results.save_row(row, overwrite)
        results.save_oof(exp_id, oof, overwrite)
    return {"folds": fold_rows, "oof": oof, "row": row, "mean": row["mean"], "sd": row["sd"], "seconds": elapsed,
            "peak_mb": peak, "notes": notes}


def fit_final(use_weights: bool = True, threshold: str = "nested", use_connectome: bool = True,
              use_chain: bool = True, use_ensemble: bool = True, fast: bool = False, *,
              X: pd.DataFrame | None = None, labels=None) -> FinalModel:
    """[B] The final model fitted on ALL train-dev children. Never loads held-out children.

    The thresholds are tuned once, on the inner out-of-fold probabilities of all train-dev children (the same
    single pass that gives the chain feature), so no held-out data is involved. The returned FinalModel has
    ``predict(X) -> DataFrame[p_adhd, p_sex, pred_adhd, pred_sex]`` for a combined feature frame (any frame that
    holds the blocks of ``final_blocks(...)``, for example from ``load_holdout``), plus ``t_adhd_`` / ``t_sex_``.
    """
    spec_a, spec_s, chain, _ = _resolve(use_connectome, use_chain, use_ensemble)
    if X is None:
        X = features.load_features(sorted(dict.fromkeys([*spec_a.blocks, *spec_s.blocks]), key=lambda b: b != "meta_clean"))
    ya, ys = _labels(X, labels)
    return _final_model(spec_a, spec_s, chain, use_weights, threshold, fast).fit(X, ya, ys)


# --------------------------------------------------------------------------------------
# Submission
# --------------------------------------------------------------------------------------
def check_submission(sub: pd.DataFrame, sample_path=None) -> dict:
    """Checks of a submission frame against the format (and, if the file exists, the sample submission).

    Always: columns, unique ids, 0/1 integer values, no id from the labelled children (train-dev or held-out).
    Only when ``sample_path`` (default config.SAMPLE_SUBMISSION_PATH) exists: same row count, same id set and the
    same column names as the sample. Returns {check: bool or None}; None = could not be checked.
    """
    from src.config import SAMPLE_SUBMISSION_PATH, TARGET_ADHD, TARGET_SEX
    from src.cv import load_holdout_ids
    sample_path = SAMPLE_SUBMISSION_PATH if sample_path is None else sample_path
    cols = [ID_COL, TARGET_ADHD, TARGET_SEX]
    labelled = features._read("labels", "train").index
    out = {"columns_are_participant_id_ADHD_Outcome_Sex_F": list(sub.columns) == cols,
           "ids_unique": bool(sub[ID_COL].is_unique),
           "values_are_0_1_integers": bool(all(pd.api.types.is_integer_dtype(sub[c]) and sub[c].isin([0, 1]).all()
                                               for c in cols[1:])),
           "no_labelled_child_in_submission": not bool(set(sub[ID_COL].astype(str)) & (set(labelled) | set(load_holdout_ids())))}
    from pathlib import Path
    if Path(sample_path).exists():
        s = pd.read_excel(sample_path)
        out["sample_columns_equal"] = list(s.columns) == cols
        out["sample_row_count_equal"] = len(s) == len(sub)
        out["sample_ids_equal"] = set(s[ID_COL].astype(str)) == set(sub[ID_COL].astype(str))
        out["same_order_as_sample"] = list(s[ID_COL].astype(str)) == list(sub[ID_COL].astype(str))
    else:
        out.update({k: None for k in ("sample_columns_equal", "sample_row_count_equal", "sample_ids_equal",
                                      "same_order_as_sample")})
    return out


def make_submission(path="outputs/submission.csv", fast: bool = False, **switches) -> pd.DataFrame:
    """[B] Fit the final model on all train-dev children and predict the Kaggle TEST children.

    Writes ``path`` (columns participant_id, ADHD_Outcome, Sex_F; 0/1 integers) in the order of the test feature
    files, or in the sample submission's order if that file exists. Uses ``fit_final(**switches)`` (the held-out
    children are never loaded) and ``features.load_features(blocks, split='test')`` for the test children.
    Returns the submission frame.
    """
    from pathlib import Path

    from src.config import ROOT_DIR, SAMPLE_SUBMISSION_PATH, TARGET_ADHD, TARGET_SEX
    model = fit_final(fast=fast, **switches)
    blocks = final_blocks(**{k: v for k, v in switches.items() if k in ("use_connectome", "use_chain", "use_ensemble")})
    X_test = features.load_features(blocks, split="test")
    pred = model.predict(X_test)
    sub = pd.DataFrame({ID_COL: X_test.index.astype(str), TARGET_ADHD: pred["pred_adhd"].to_numpy(dtype=int),
                        TARGET_SEX: pred["pred_sex"].to_numpy(dtype=int)})
    if Path(SAMPLE_SUBMISSION_PATH).exists():
        order = pd.read_excel(SAMPLE_SUBMISSION_PATH)[ID_COL].astype(str)
        sub = sub.set_index(ID_COL).loc[order].reset_index()
    else:                                    # the order of the cached test file (features sorts by id)
        raw_order = features._read(blocks[0], "test").index.astype(str)
        sub = sub.set_index(ID_COL).loc[raw_order].reset_index()
    out = Path(path) if Path(path).is_absolute() else ROOT_DIR / path
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    sub.attrs["model"] = model
    return sub


# --------------------------------------------------------------------------------------
# E45: per-sex ADHD thresholds
# --------------------------------------------------------------------------------------
def tune_persex_thresholds(y_adhd, pred_female, p_adhd, weights, grid=THRESHOLD_GRID):
    """Two ADHD thresholds (predicted-female group, predicted-male group) maximising the OVERALL weighted ADHD F1.

    The project F1 is computed over all children, so the two thresholds are searched jointly on the grid (weighted
    true/false positives and false negatives of each group are tabulated once per threshold). Ties go to the pair
    closest to 0.5. Returns (t_female, t_male, best_f1). A group with no children keeps the threshold 0.5.
    """
    y, p, w = np.asarray(y_adhd, dtype=int), np.asarray(p_adhd, dtype=float), np.asarray(weights, dtype=float)
    f = np.asarray(pred_female, dtype=bool)
    grid = np.asarray(grid)

    def counts(m):
        pred = p[m][None, :] >= grid[:, None]                   # (thresholds, children)
        yy, ww = y[m][None, :], w[m][None, :]
        return ((pred & (yy == 1)) * ww).sum(1), ((pred & (yy == 0)) * ww).sum(1), ((~pred & (yy == 1)) * ww).sum(1)

    tpf, fpf, fnf = counts(f)
    tpm, fpm, fnm = counts(~f)
    TP, FP, FN = tpf[:, None] + tpm[None, :], fpf[:, None] + fpm[None, :], fnf[:, None] + fnm[None, :]
    F1 = np.divide(2 * TP, 2 * TP + FP + FN, out=np.zeros_like(TP), where=(2 * TP + FP + FN) > 0)
    best = np.argwhere(np.isclose(F1, F1.max()))
    dist = np.abs(grid[best[:, 0]] - 0.5) + np.abs(grid[best[:, 1]] - 0.5)
    i, j = best[int(np.argmin(dist))]
    t_f = float(grid[i]) if f.any() else 0.5
    t_m = float(grid[j]) if (~f).any() else 0.5
    return t_f, t_m, float(F1[i, j])


class PerSexFinalModel(FinalModel):
    """FinalModel whose ADHD decision uses one threshold for children PREDICTED female and one for children predicted
    male. The predicted sex is p_sex >= the tuned sex threshold (the true sex is never used). Both ADHD thresholds
    are tuned on the same inner out-of-fold probabilities of the training rows that give the FINAL thresholds, with the
    2x metric weights. Probabilities and sex predictions are identical to FinalModel; only pred_adhd changes."""

    def fit(self, X, y_adhd, y_sex):
        super().fit(X, y_adhd, y_sex)
        ya, ys = np.asarray(y_adhd, dtype=int), np.asarray(y_sex, dtype=int)
        pred_f = self.oof_["p_sex"].to_numpy() >= self.t_sex_
        self.t_adhd_female_, self.t_adhd_male_, _ = tune_persex_thresholds(
            ya, pred_f, self.oof_["p_adhd"].to_numpy(), sample_weights(ya, ys))
        return self

    def predict(self, X) -> pd.DataFrame:
        out = super().predict(X)
        t = np.where(out["pred_sex"].to_numpy() == 1, self.t_adhd_female_, self.t_adhd_male_)
        out["pred_adhd"] = (out["p_adhd"].to_numpy() >= t).astype(int)
        return out


def persex_cv(exp_id: str, description: str, overwrite: bool = False, verbose: bool = True) -> dict:
    """E45-persex: the FINAL configuration (best_adhd_spec + best_sex_spec, no chain, 2x, nested) with per-sex ADHD
    thresholds. Same folds. The fold's ADHD F1 / accuracy / score are computed from the per-row predictions; t_adhd
    in the row is the mean of the two thresholds (t_adhd_female / t_adhd_male are stored as extra fold fields)."""
    from src.metrics import score_components
    results.assert_free(exp_id, overwrite)
    t0 = time.time()
    spec_a, spec_s = models_adhd.best_adhd_spec(), models_sex.best_sex_spec()
    X = features.load_features(sorted(dict.fromkeys([*spec_a.blocks, *spec_s.blocks]), key=lambda b: b != "meta_clean"))
    ya, ys = (s.to_numpy(dtype=int) for s in features.get_labels(X.index))
    folds = features.get_folds(X.index)
    fold_rows, parts = [], []
    for tr, va in cv.iter_folds(X.index, folds):
        k, t1 = int(folds.loc[X.index[va[0]]]), time.time()
        m = PerSexFinalModel(spec_a, spec_s, use_chain=False, use_weights=True, threshold="nested").fit(X.iloc[tr], ya[tr], ys[tr])
        out = m.predict(X.iloc[va])
        fm = results.fold_metrics(ya[va], ys[va], out["p_adhd"], out["p_sex"], (m.t_adhd_female_ + m.t_adhd_male_) / 2,
                                  m.t_sex_, fit_seconds=time.time() - t1, fold=k, n_train=len(tr), n_valid=len(va),
                                  t_adhd_female=m.t_adhd_female_, t_adhd_male=m.t_adhd_male_,
                                  t_adhd_single=m.t_adhd_, pred_female_rate=float(out["pred_sex"].mean()),
                                  sex_threshold_at_floor=bool(m.t_sex_ <= THRESHOLD_GRID[0] + 1e-9))
        sc = score_components(ya[va], ys[va], out["pred_adhd"], out["pred_sex"])      # 0/1 predictions, per-sex routing
        fm.update(f1_adhd=sc["f1_adhd"], score=sc["score"], acc_adhd=float((out["pred_adhd"].to_numpy() == ya[va]).mean()))
        fold_rows.append(fm)
        parts.append(pd.DataFrame({ID_COL: X.index[va], "fold": k, **out.reset_index(drop=True).to_dict("series")}))
        if verbose:
            print(f"  fold {k}: ADHD F1 {fm['f1_adhd']:.3f}  Sex F1 {fm['f1_sex']:.3f}  t_adhd female/male "
                  f"{m.t_adhd_female_:.2f}/{m.t_adhd_male_:.2f} (single {m.t_adhd_:.2f})  ({fm['fit_seconds']:.0f} s)", flush=True)
    oof = pd.concat(parts, ignore_index=True).sort_values(ID_COL, ignore_index=True)
    row = results.make_row(exp_id, "B", "both", description, fold_rows,
                           specs={"adhd": spec_a.describe(), "sex": spec_s.describe()},
                           settings={"sample_weight": "2x", "threshold": "nested", "inner_splits": INNER_SPLITS,
                                     "persex_adhd_thresholds": True, "chain": False, "n_train_dev": len(X),
                                     "elapsed_seconds": round(time.time() - t0, 1)})
    results.save_row(row, overwrite)
    results.save_oof(exp_id, oof, overwrite)
    return row


# --------------------------------------------------------------------------------------
# E25-full: out-of-fold stacking over the members of E24-full
# --------------------------------------------------------------------------------------
STACK_SPLITS = 4


class _Member:
    """One stack member on the rows given: its preprocessing (every step before the final model; all of them are
    unsupervised for the specs used here) is fitted ONCE, without labels, like ``_Shared``; the stack and calibration
    folds only refit the final model on rows of the transformed matrix. The tangent-space fit is the cached one of
    fast mode, so the stack costs no new Riemannian fit."""

    def __init__(self, spec, X):
        self.pre, self.final = _split_pipeline(spec.fresh())
        self.Z = _arr(self.pre.fit_transform(X))

    def transform(self, X):
        return _arr(self.pre.transform(X))


def _calibrated(est):
    from sklearn.calibration import CalibratedClassifierCV
    return CalibratedClassifierCV(clone(est), method="sigmoid", cv=3)


def _fit_stack(members, y, w, rows):
    """Stack fitted on ``rows`` (positions into the member matrices): StratifiedKFold(STACK_SPLITS, SEED) gives the
    out-of-fold probabilities of the sigmoid-calibrated members; a LogisticRegression meta-learner (with the 2x weights)
    is fitted on them; the members are then refitted on all ``rows``. Returns (members' fitted estimators, meta)."""
    yr, wr = y[rows], None if w is None else w[rows]
    P = np.full((len(rows), len(members)), np.nan)
    for a, b in StratifiedKFold(STACK_SPLITS, shuffle=True, random_state=SEED).split(np.zeros(len(rows)), yr):
        for i, m in enumerate(members):
            est = _fit_weighted(_calibrated(m.final), m.Z[rows[a]], yr[a], None if wr is None else wr[a])
            P[b, i] = est.predict_proba(m.Z[rows[b]])[:, 1]
    meta = LogisticRegression(max_iter=1000, random_state=SEED).fit(P, yr, sample_weight=wr)
    return [_fit_weighted(_calibrated(m.final), m.Z[rows], yr, wr) for m in members], meta


def _stack_predict(ests, meta, Zs):
    return meta.predict_proba(np.column_stack([e.predict_proba(Z)[:, 1] for e, Z in zip(ests, Zs)]))[:, 1]


def _stack_target(specs, X, y, w, splits):
    """(predict function X -> P(class 1), out-of-fold probabilities over ``splits`` or None) of the stack of ``specs``."""
    members = [_Member(s, X) for s in specs]
    oof = None
    if splits is not None:
        oof = np.full(len(y), np.nan)
        for itr, iva in splits:
            ests, meta = _fit_stack(members, y, w, itr)
            oof[iva] = _stack_predict(ests, meta, [m.Z[iva] for m in members])
    ests, meta = _fit_stack(members, y, w, np.arange(len(y)))
    return (lambda Xe: _stack_predict(ests, meta, [m.transform(Xe) for m in members])), oof


class StackFinalModel(FinalModel):
    """FinalModel with a stack per target (``adhd_specs`` / ``sex_specs``: lists of ModelSpec, no chain), same inner
    folds, 2x weights and nested thresholds. Each member's preprocessing is fitted once per fit() call on the rows
    given (labels-free); everything supervised (members, calibration, meta-learner, thresholds) is refitted per stack."""

    def __init__(self, adhd_specs, sex_specs, use_weights: bool = True, threshold: str = "nested"):
        super().__init__(adhd_specs[0], sex_specs[0], use_chain=False, use_weights=use_weights, threshold=threshold)
        self.adhd_specs, self.sex_specs = list(adhd_specs), list(sex_specs)

    def fit(self, X, y_adhd, y_sex):
        ya, ys = np.asarray(y_adhd, dtype=int), np.asarray(y_sex, dtype=int)
        w_metric = sample_weights(ya, ys)
        w = w_metric if self.use_weights else None
        tuned = self.threshold != "fixed"
        splits = _inner_splits(ya, ys) if tuned else None
        self.sex_proba_, p_s_in = _stack_target(self.sex_specs, X, ys, w, splits)
        self.adhd_proba_, p_a_in = _stack_target(self.adhd_specs, X, ya, w, splits)
        if self.threshold == "fixed":
            self.t_adhd_, self.t_sex_ = 0.5, 0.5
        elif self.threshold == "joint":
            self.t_adhd_, self.t_sex_, _ = tune_joint_thresholds(ya, ys, p_a_in, p_s_in)
        else:
            self.t_adhd_ = tune_threshold(ya, p_a_in, w_metric)[0]
            self.t_sex_ = tune_threshold(ys, p_s_in, w_metric)[0]
        self.oof_ = (pd.DataFrame({"p_adhd": p_a_in, "p_sex": p_s_in}, index=X.index) if tuned else None)
        return self

    def predict(self, X) -> pd.DataFrame:
        p_s, p_a = self.sex_proba_(X), self.adhd_proba_(X)
        return pd.DataFrame({"p_adhd": p_a, "p_sex": p_s, "pred_adhd": (p_a >= self.t_adhd_).astype(int),
                             "pred_sex": (p_s >= self.t_sex_).astype(int)}, index=X.index)


def stack_cv(exp_id: str, description: str, n_adhd: int = 3, n_sex_meta: int = 1, overwrite: bool = False,
             verbose: bool = True) -> dict:
    """E25-full: the members of E24-full (e24_full_specs) combined by out-of-fold stacking instead of equal-weight
    voting, on the shared folds with 2x weights and nested thresholds. Saves the standard row."""
    results.assert_free(exp_id, overwrite)
    t0 = time.time()
    adhd = voting_members("adhd", n_adhd)
    sex = [models_sex.best_sex_spec(), *voting_members("sex", n_sex_meta)]
    blocks = sorted(dict.fromkeys(b for s in [*adhd, *sex] for b in s.blocks), key=lambda b: b != "meta_clean")
    X = features.load_features(blocks)
    ya, ys = features.get_labels(X.index)
    folds = features.get_folds(X.index)
    fold_rows, oof = cross_validate_final(X, ya, ys, folds, lambda: StackFinalModel(adhd, sex), verbose=verbose)
    row = results.make_row(exp_id, "B", "both", description, fold_rows,
                           specs={"adhd": {"name": "stack-" + "+".join(s.name for s in adhd),
                                           "blocks": blocks, "notes": "OOF stack, see description"},
                                  "sex": {"name": "stack-" + "+".join(s.name for s in sex),
                                          "blocks": blocks, "notes": "OOF stack, see description"}},
                           settings={"sample_weight": "2x", "threshold": "nested", "inner_splits": INNER_SPLITS,
                                     "stack_splits": STACK_SPLITS, "n_train_dev": len(X),
                                     "elapsed_seconds": round(time.time() - t0, 1)})
    results.save_row(row, overwrite)
    results.save_oof(exp_id, oof, overwrite)
    return row
