"""[A] Shared feature access for every experiment.

All experiments read the same cached STATELESS feature blocks (``data/processed/<block>_<split>.parquet``,
built by ``python -m src.build_features``). Every column is prefixed with its block name and a double
underscore (``edges_fisherz__0throw_1thcolumn``) so blocks never collide in one combined frame.
A ``BlockSelector`` at the start of each model pipeline keeps only the blocks that model needs and
strips the prefix again, so the transformers in ``src/`` see their original column names.

Held-out children are excluded from ``load_features(split='train')``. They can only be read through
``load_holdout(..., confirm_final_scoring=True)`` at final scoring time.

Memory: edge blocks are float32 (about 77 MB per block for the train-dev children). Load only the
blocks you need; the raw connectome CSVs are never read here.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import ID_COL, PROCESSED_DIR, TARGET_ADHD, TARGET_SEX
from src.cv import load_folds, load_holdout_ids

SEP = "__"

#: Names of the cached feature files (``<name>_train.parquet`` / ``<name>_test.parquet``).
BLOCKS = ["meta_clean", "edges_raw", "edges_fisherz", "node_stats", "graph_metrics", "eigen_spectrum",
          "partial_corr_edges", "edges_subject_z", "edges_meanreg"]
#: Blocks whose columns are the 19,900 edge names; two of them cannot be selected together.
EDGE_BLOCKS = ["edges_raw", "edges_fisherz", "partial_corr_edges", "edges_subject_z", "edges_meanreg"]

_LABELS_NAME = "labels"


def _path(name: str, split: str):
    return PROCESSED_DIR / f"{name}_{split}.parquet"


def _read(name: str, split: str) -> pd.DataFrame:
    p = _path(name, split)
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run `python -m src.build_features`")
    df = pd.read_parquet(p)
    df.index = df.index.astype(str)
    df.index.name = ID_COL
    return df


def _check_blocks(blocks: Sequence[str]) -> list[str]:
    if isinstance(blocks, str):
        raise TypeError("blocks must be a list of block names, not a single string")
    blocks = list(blocks)
    if not blocks:
        raise ValueError("blocks is empty")
    if len(set(blocks)) != len(blocks):
        raise ValueError(f"duplicate block names in {blocks}")
    unknown = [b for b in blocks if b not in BLOCKS]
    if unknown:
        raise ValueError(f"unknown block(s) {unknown}; available: {BLOCKS}")
    return blocks


def _load(blocks: Sequence[str], split: str, ids: pd.Index | None) -> pd.DataFrame:
    """Read the requested blocks, keep ``ids`` (sorted) or all rows, prefix and concatenate."""
    blocks = _check_blocks(blocks)
    frames, index = [], ids
    for name in blocks:
        df = _read(name, split)
        if index is None:
            index = pd.Index(sorted(df.index), name=ID_COL)
        missing = index.difference(df.index)
        if len(missing):
            raise KeyError(f"{len(missing)} children missing from block '{name}' ({split})")
        df = df.loc[index]                       # one copy; the full parquet frame is freed below
        df.columns = [f"{name}{SEP}{c}" for c in df.columns]
        frames.append(df)
    out = frames[0] if len(frames) == 1 else pd.concat(frames, axis=1, copy=False)
    del frames
    out.index.name = ID_COL
    return out


def train_dev_ids() -> pd.Index:
    """Sorted participant_id of the train-dev children (all labelled children minus the held-out set)."""
    ids = pd.Index(sorted(_read(_LABELS_NAME, "train").index), name=ID_COL)
    return pd.Index(sorted(ids.difference(load_holdout_ids())), name=ID_COL)


def load_features(blocks: Sequence[str], split: str = "train") -> pd.DataFrame:
    """Combined feature frame indexed by participant_id; every column is ``<block>__<column>``.

    split='train' returns the train-dev children only (the held-out 20% are excluded).
    split='test' returns the competition test children (no labels exist for them).
    Rows are sorted by participant_id.
    """
    if split == "train":
        return _load(blocks, "train", train_dev_ids())
    if split == "test":
        return _load(blocks, "test", None)
    raise ValueError("split must be 'train' or 'test'")


def load_holdout(blocks: Sequence[str], confirm_final_scoring: bool = False) -> pd.DataFrame:
    """Features of the held-out children. Only for the final score: needs confirm_final_scoring=True."""
    if confirm_final_scoring is not True:
        raise PermissionError(
            "The held-out set is only used for the final score. Pass confirm_final_scoring=True "
            "if (and only if) this is the final scoring run.")
    return _load(blocks, "train", pd.Index(sorted(load_holdout_ids()), name=ID_COL))


def get_labels(index: pd.Index, confirm_final_scoring: bool = False) -> tuple[pd.Series, pd.Series]:
    """(y_adhd, y_sex) for the children in ``index``, as int Series indexed by participant_id.

    Held-out children are refused unless confirm_final_scoring=True.
    """
    index = pd.Index(index, name=ID_COL).astype(str)
    if not confirm_final_scoring:
        held = index.intersection(load_holdout_ids())
        if len(held):
            raise PermissionError(f"{len(held)} held-out children in index; labels are only for "
                                  "final scoring (confirm_final_scoring=True)")
    lab = _read(_LABELS_NAME, "train")
    missing = index.difference(lab.index)
    if len(missing):
        raise KeyError(f"{len(missing)} children have no label (test children?)")
    lab = lab.loc[index]
    return lab[TARGET_ADHD].astype(int), lab[TARGET_SEX].astype(int)


def get_folds(index: pd.Index) -> pd.Series:
    """Fold number (0..4, results/folds.csv) for each child in ``index``."""
    index = pd.Index(index, name=ID_COL).astype(str)
    f = load_folds().reindex(index)
    if f.isna().any():
        raise ValueError(f"{int(f.isna().sum())} children have no fold (held-out or unknown ids)")
    return f.astype(int).rename("fold")


class BlockSelector(BaseEstimator, TransformerMixin):
    """First step of every ModelSpec pipeline: keep the columns of ``blocks`` and strip the prefix.

    Input is the combined frame from ``load_features``; output is a DataFrame whose columns have
    their original names (``<block>__`` removed), in the order of ``blocks``. Two blocks that share
    column names (for example two edge blocks) cannot be selected together; that raises an error.
    It learns nothing from the rows, so it is fold-safe.
    """

    def __init__(self, blocks):
        self.blocks = blocks

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("BlockSelector needs the combined feature DataFrame from load_features")
        blocks = [self.blocks] if isinstance(self.blocks, str) else list(self.blocks)
        by_block: dict[str, list[str]] = {b: [] for b in blocks}
        for c in X.columns:
            b = str(c).split(SEP, 1)[0]
            if b in by_block:
                by_block[b].append(c)
        empty = [b for b, cols in by_block.items() if not cols]
        if empty:
            raise ValueError(f"block(s) {empty} not found in the feature frame; was it loaded with "
                             f"load_features({blocks})?")
        self.columns_ = [c for b in blocks for c in by_block[b]]
        self.names_out_ = np.asarray([str(c).split(SEP, 1)[1] for c in self.columns_], dtype=object)
        dup = pd.Series(self.names_out_)
        dup = dup[dup.duplicated()]
        if len(dup):
            raise ValueError(f"blocks {blocks} share column names (e.g. {dup.iloc[0]!r}); select one "
                             "block per set of edge columns")
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        if not hasattr(self, "columns_"):
            raise RuntimeError("BlockSelector is not fitted")
        out = X[self.columns_]
        out.columns = self.names_out_
        return out

    def get_feature_names_out(self, input_features=None):
        return self.names_out_
