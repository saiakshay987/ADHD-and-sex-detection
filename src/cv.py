"""[A] Held-out split and the shared 5-fold CV (technique H1: joint 4-group stratification).

The held-out set (20%) is created once, before any label-related EDA, stratified on the joint
label group = 2*ADHD_Outcome + Sex_F with SEED from src/config.py. It is never used for any
decision until the final score. The 5 CV folds are built on the remaining 80% (train-dev) only,
and every model uses the same folds (results/folds.csv).
"""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src import results
from src.config import (FOLDS_PATH, HOLDOUT_FRAC, HOLDOUT_IDS_PATH, ID_COL, INNER_SPLITS, N_FOLDS,
                        SEED, TARGET_ADHD, TARGET_SEX)
from src.metrics import sample_weights

if TYPE_CHECKING:  # features, spec and imbalance import this module, so they are imported lazily below
    from src.spec import ModelSpec

GROUP_NAMES = {0: "male-control", 1: "female-control", 2: "male-ADHD", 3: "female-ADHD"}


def joint_group(y_adhd, y_sex) -> np.ndarray:
    """Joint label group: 2*ADHD + Sex_F -> 0 male-control, 1 female-control, 2 male-ADHD, 3 female-ADHD."""
    return 2 * np.asarray(y_adhd, dtype=int) + np.asarray(y_sex, dtype=int)


def make_holdout(labels: pd.DataFrame, test_size: float = HOLDOUT_FRAC, seed: int = SEED,
                 save: bool = True) -> tuple[pd.Index, pd.Index]:
    """Create the 20% held-out set, stratified on the joint 4-group label.

    labels : DataFrame indexed by participant_id with ADHD_Outcome and Sex_F.
    Returns (train_dev_ids, holdout_ids) as pandas Index objects of participant_id. Saves
    outputs/holdout_ids.csv when save=True.
    """
    ids = labels.index
    group = joint_group(labels[TARGET_ADHD], labels[TARGET_SEX])
    tr, ho = train_test_split(ids, test_size=test_size, stratify=group, random_state=seed)
    tr, ho = pd.Index(sorted(tr), name=ID_COL), pd.Index(sorted(ho), name=ID_COL)
    if save:
        HOLDOUT_IDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({ID_COL: ho}).to_csv(HOLDOUT_IDS_PATH, index=False)
    return tr, ho


def load_holdout_ids() -> pd.Index:
    """Read outputs/holdout_ids.csv."""
    return pd.Index(pd.read_csv(HOLDOUT_IDS_PATH)[ID_COL].astype(str), name=ID_COL)


def split_ids(labels: pd.DataFrame) -> tuple[pd.Index, pd.Index]:
    """(train_dev_ids, holdout_ids) from the saved held-out file (falls back to make_holdout)."""
    if HOLDOUT_IDS_PATH.exists():
        ho = load_holdout_ids()
        tr = labels.index.difference(ho)
        return pd.Index(sorted(tr), name=ID_COL), ho
    return make_holdout(labels)


def make_folds(labels_trdev: pd.DataFrame, n_splits: int = N_FOLDS, seed: int = SEED,
               save: bool = True) -> pd.Series:
    """StratifiedKFold(5, shuffle, SEED) on the joint group, train-dev children only.

    Returns a Series fold (0..4) indexed by participant_id; saves results/folds.csv.
    """
    ids = pd.Index(sorted(labels_trdev.index), name=ID_COL)
    lab = labels_trdev.loc[ids]
    group = joint_group(lab[TARGET_ADHD], lab[TARGET_SEX])
    fold = pd.Series(-1, index=ids, name="fold")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, va) in enumerate(skf.split(np.zeros(len(ids)), group)):
        fold.iloc[va] = k
    assert (fold >= 0).all()
    if save:
        FOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        fold.reset_index().to_csv(FOLDS_PATH, index=False)
    return fold


def load_folds() -> pd.Series:
    """Read results/folds.csv as a Series fold indexed by participant_id."""
    df = pd.read_csv(FOLDS_PATH)
    return df.assign(**{ID_COL: df[ID_COL].astype(str)}).set_index(ID_COL)["fold"]


def iter_folds(index: pd.Index, folds: pd.Series | None = None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_pos, valid_pos) positional indices into ``index`` for each fold 0..K-1.

    ``index`` must contain only train-dev children. Use as ``cv=list(iter_folds(X.index))`` in
    sklearn's cross_val_score / cross_val_predict.
    """
    folds = load_folds() if folds is None else folds
    f = folds.reindex(index)
    if f.isna().any():
        raise ValueError(f"{int(f.isna().sum())} children have no fold (held-out rows in X?)")
    f = f.to_numpy()
    for k in sorted(np.unique(f)):
        yield np.where(f != k)[0], np.where(f == k)[0]


def fold_ids(k: int, folds: pd.Series | None = None) -> tuple[pd.Index, pd.Index]:
    """(train_ids, valid_ids) for fold k, as participant_id Index objects."""
    folds = load_folds() if folds is None else folds
    return folds.index[folds != k], folds.index[folds == k]


def group_counts(labels: pd.DataFrame) -> pd.Series:
    """Number of children in each of the 4 joint groups."""
    g = pd.Series(joint_group(labels[TARGET_ADHD], labels[TARGET_SEX]), index=labels.index)
    return g.map(GROUP_NAMES).value_counts().reindex(list(GROUP_NAMES.values()), fill_value=0)


# --------------------------------------------------------------------------------------
# Experiment runner (shared harness): every Table 1 row comes from run_cv or results.save_row
# --------------------------------------------------------------------------------------
SAMPLE_WEIGHT_MODES = ("none", "2x")
THRESHOLD_MODES = ("fixed", "nested", "joint")
FOCUS_MODES = ("adhd", "sex", "both")


def _weight_params(est, w) -> dict:
    """fit() kwargs that deliver ``sample_weight`` to the final estimator of ``est``.

    Pipelines route it to their last step by name (``model__sample_weight``), recursively for nested
    Pipelines. Resampling pipelines (imblearn samplers) change the row count and cannot take row weights.
    """
    if isinstance(est, Pipeline):
        name, last = est.steps[-1]
        if last is None or isinstance(last, str):
            raise ValueError("the last Pipeline step must be an estimator to receive sample_weight")
        return {f"{name}__{k}": v for k, v in _weight_params(last, w).items()}
    if "sample_weight" in inspect.signature(est.fit).parameters:
        return {"sample_weight": w}
    raise ValueError(f"{type(est).__name__}.fit does not accept sample_weight; use sample_weight='none' "
                     "for this spec")


def _fit_predict(spec: "ModelSpec", X_tr, y_tr, X_va, w_fit) -> np.ndarray:
    """Fit a FRESH estimator on the training rows and return P(class 1) for the validation rows."""
    est = spec.fresh()
    est.fit(X_tr, y_tr, **({} if w_fit is None else _weight_params(est, w_fit)))
    if not hasattr(est, "predict_proba"):
        raise TypeError(f"spec '{spec.name}': the estimator has no predict_proba")
    return est.predict_proba(X_va)[:, 1]


def _inner_thresholds(spec_adhd, spec_sex, X_tr, ya_tr, ys_tr, w_fit, mode: str) -> tuple[float, float]:
    """Thresholds for one outer fold, from the OUTER TRAINING rows only.

    Inner StratifiedKFold(INNER_SPLITS, SEED) on the joint 4-group label gives out-of-fold
    probabilities for each target; the thresholds maximise the 2x-weighted F1 (per target for
    'nested', jointly on the project score for 'joint').
    """
    from src.imbalance import tune_joint_thresholds, tune_threshold  # imbalance imports this module
    n = len(ya_tr)
    p_a, p_s = np.full(n, np.nan), np.full(n, np.nan)
    inner = StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=SEED)
    for itr, iva in inner.split(np.zeros(n), joint_group(ya_tr, ys_tr)):
        X_i, X_v = X_tr.iloc[itr], X_tr.iloc[iva]
        wf = None if w_fit is None else w_fit[itr]
        p_a[iva] = _fit_predict(spec_adhd, X_i, ya_tr[itr], X_v, wf)
        p_s[iva] = _fit_predict(spec_sex, X_i, ys_tr[itr], X_v, wf)
    if mode == "joint":
        t_a, t_s, _ = tune_joint_thresholds(ya_tr, ys_tr, p_a, p_s)
        return t_a, t_s
    w = sample_weights(ya_tr, ys_tr)
    return tune_threshold(ya_tr, p_a, w)[0], tune_threshold(ys_tr, p_s, w)[0]


def cross_validate_specs(X: pd.DataFrame, y_adhd, y_sex, folds: pd.Series, spec_adhd: "ModelSpec",
                         spec_sex: "ModelSpec", *, sample_weight: str = "none", threshold: str = "fixed",
                         fixed_thresholds: Sequence[float] = (0.5, 0.5),
                         verbose: bool = False) -> tuple[list[dict], pd.DataFrame]:
    """The CV loop behind run_cv, on data already in memory (train-dev rows only).

    Returns (per-fold metric dicts, OOF frame). Per fold: fresh estimators are fitted on the training
    rows only; thresholds ('nested'/'joint') are chosen from inner CV on those same training rows.
    """
    for val, allowed, what in ((sample_weight, SAMPLE_WEIGHT_MODES, "sample_weight"),
                               (threshold, THRESHOLD_MODES, "threshold")):
        if val not in allowed:
            raise ValueError(f"{what} must be one of {allowed}, got {val!r}")
    ya, ys = np.asarray(y_adhd, dtype=int), np.asarray(y_sex, dtype=int)
    fold_rows, oof_parts = [], []
    for tr, va in iter_folds(X.index, folds):
        t0 = time.time()
        k = int(folds.loc[X.index[va[0]]])
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        w_fit = sample_weights(ya[tr], ys[tr]) if sample_weight == "2x" else None
        p_a = _fit_predict(spec_adhd, X_tr, ya[tr], X_va, w_fit)
        p_s = _fit_predict(spec_sex, X_tr, ys[tr], X_va, w_fit)
        if threshold == "fixed":
            t_a, t_s = map(float, fixed_thresholds)
        else:
            t_a, t_s = _inner_thresholds(spec_adhd, spec_sex, X_tr, ya[tr], ys[tr], w_fit, threshold)
        m = results.fold_metrics(ya[va], ys[va], p_a, p_s, t_a, t_s, fit_seconds=time.time() - t0,
                                 fold=k, n_train=len(tr), n_valid=len(va))
        fold_rows.append(m)
        oof_parts.append(pd.DataFrame({ID_COL: X.index[va], "fold": k, "p_adhd": p_a, "p_sex": p_s,
                                       "pred_adhd": (p_a >= t_a).astype(int),
                                       "pred_sex": (p_s >= t_s).astype(int)}))
        if verbose:
            print(f"  fold {k}: ADHD F1 {m['f1_adhd']:.3f}  Sex F1 {m['f1_sex']:.3f}  "
                  f"score {m['score']:.3f}  ({m['fit_seconds']:.0f} s)", flush=True)
    oof = pd.concat(oof_parts, ignore_index=True).sort_values(ID_COL, ignore_index=True)
    return fold_rows, oof


@dataclass
class CVResult:
    """Output of run_cv: the row dict, the OOF frame and the files written (if saved)."""
    row: dict
    oof: pd.DataFrame
    paths: tuple = ()

    def table1_line(self) -> str:
        r = self.row
        pm = lambda k: f"{r['mean'][k]:.3f} ± {r['sd'][k]:.3f}"  # noqa: E731
        return (f"{r['exp_id']}  ADHD F1 {pm('f1_adhd')} | Sex F1 {pm('f1_sex')} | "
                f"Project score {pm('score')} | ADHD acc {r['mean']['acc_adhd']:.3f} | "
                f"Sex acc {r['mean']['acc_sex']:.3f}")

    def summary(self) -> None:
        """Print the Table 1 line (mean ± sd over the folds)."""
        print(self.table1_line())


def run_cv(exp_id: str, owner: str, description: str, spec_adhd: "ModelSpec", spec_sex: "ModelSpec", *,
           focus: str = "adhd", sample_weight: str = "none", threshold: str = "fixed",
           fixed_thresholds: Sequence[float] = (0.5, 0.5), extra_features: dict | None = None,
           overwrite: bool = False, save: bool = True, verbose: bool = True) -> CVResult:
    """Cross-validate one experiment on the shared 5 folds and write its standard Table 1 row.

    spec_adhd / spec_sex : ModelSpec for each target (the one for the other target is normally
        ``reference_meta_spec``). Each is fitted fresh on the training rows of every fold.
    focus : 'adhd' | 'sex' | 'both' (recorded in the row; which target the experiment is about).
    sample_weight : 'none' or '2x' (weight 2 for female-ADHD children, fitted for BOTH targets).
    threshold : 'fixed' (``fixed_thresholds``), 'nested' (per target, tuned on inner out-of-fold
        predictions of the outer training rows) or 'joint' (the pair maximising the project score).
    extra_features : optional {block_name: DataFrame indexed by participant_id} of extra STATELESS
        features; the specs select them by block name like the cached blocks.
    overwrite : replace an existing row with the same exp_id (default: refuse).
    save : write results/rows/<exp_id>.json and results/oof/<exp_id>.csv.

    Only train-dev children are loaded; the held-out set is never touched.
    """
    from src import features  # imported lazily: features imports this module

    if focus not in FOCUS_MODES:
        raise ValueError(f"focus must be one of {FOCUS_MODES}, got {focus!r}")
    results.check_exp_id(exp_id)
    if save:
        results.assert_free(exp_id, overwrite)       # fail before the (long) run, not after
    for spec in (spec_adhd, spec_sex):
        spec.check()
    extra_features = extra_features or {}
    if not isinstance(extra_features, dict):
        raise TypeError("extra_features must be a dict {block_name: DataFrame}")
    clash = [b for b in extra_features if b in features.BLOCKS or features.SEP in b]
    if clash:
        raise ValueError(f"extra block names {clash} clash with cached blocks or contain '__'")

    t0 = time.time()
    wanted = list(dict.fromkeys([*spec_adhd.blocks, *spec_sex.blocks]))
    unknown = [b for b in wanted if b not in features.BLOCKS and b not in extra_features]
    if unknown:
        raise ValueError(f"specs use blocks {unknown} that are neither cached nor in extra_features")
    cached = [b for b in wanted if b in features.BLOCKS]
    parts = [features.load_features(cached)] if cached else []
    index = parts[0].index if parts else features.train_dev_ids()
    for name, df in extra_features.items():
        df = df.copy()
        df.index = df.index.astype(str)
        missing = index.difference(df.index)
        if len(missing):
            raise KeyError(f"extra block '{name}' lacks {len(missing)} train-dev children")
        df = df.loc[index]
        df.columns = [f"{name}{features.SEP}{c}" for c in df.columns]
        parts.append(df)
    X = parts[0] if len(parts) == 1 else pd.concat(parts, axis=1, copy=False)
    del parts
    y_adhd, y_sex = features.get_labels(X.index)
    folds = features.get_folds(X.index)

    if verbose:
        print(f"[{exp_id}] {len(X)} children x {X.shape[1]} columns, focus={focus}, "
              f"sample_weight={sample_weight}, threshold={threshold}", flush=True)
    fold_rows, oof = cross_validate_specs(X, y_adhd, y_sex, folds, spec_adhd, spec_sex,
                                          sample_weight=sample_weight, threshold=threshold,
                                          fixed_thresholds=fixed_thresholds, verbose=verbose)
    row = results.make_row(
        exp_id, owner, focus, description, fold_rows,
        specs={"adhd": spec_adhd.describe(), "sex": spec_sex.describe()},
        settings={"sample_weight": sample_weight, "threshold": threshold,
                  "fixed_thresholds": [float(t) for t in fixed_thresholds],
                  "extra_features": sorted(extra_features), "n_train_dev": len(X),
                  "inner_splits": INNER_SPLITS if threshold != "fixed" else None,
                  "elapsed_seconds": round(time.time() - t0, 1)})
    paths = ()
    if save:
        paths = (results.save_row(row, overwrite), results.save_oof(exp_id, oof, overwrite))
    return CVResult(row, oof, paths)
