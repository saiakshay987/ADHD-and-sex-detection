"""[A] Held-out split and the shared 5-fold CV (technique H1: joint 4-group stratification).

The held-out set (20%) is created once, before any label-related EDA, stratified on the joint
label group = 2*ADHD_Outcome + Sex_F with SEED from src/config.py. It is never used for any
decision until the final score. The 5 CV folds are built on the remaining 80% (train-dev) only,
and every model uses the same folds (results/folds.csv).
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (FOLDS_PATH, HOLDOUT_FRAC, HOLDOUT_IDS_PATH, ID_COL, N_FOLDS, SEED,
                        TARGET_ADHD, TARGET_SEX)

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
