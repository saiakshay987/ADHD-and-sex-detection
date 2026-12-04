"""Held-out split and folds: no overlap, 4-group proportions match within 1 child per group."""
import numpy as np
import pandas as pd
import pytest

from src.config import FOLDS_PATH, HOLDOUT_FRAC, HOLDOUT_IDS_PATH
from src.cv import GROUP_NAMES, group_counts, joint_group, load_folds, load_holdout_ids, make_folds, make_holdout


def _synthetic_labels(n=500, seed=0):
    rng = np.random.default_rng(seed)
    ids = pd.Index([f"id{i:04d}" for i in range(n)], name="participant_id")
    return pd.DataFrame({"ADHD_Outcome": rng.random(n) < 0.68, "Sex_F": rng.random(n) < 0.34},
                        index=ids).astype(int)


def _check_split(labels, tr, ho):
    assert len(set(tr) & set(ho)) == 0
    assert set(tr) | set(ho) == set(labels.index)
    full, held = group_counts(labels), group_counts(labels.loc[ho])
    expected = full * len(ho) / len(labels)
    assert (held - expected).abs().max() <= 1.0, (held, expected)


def test_synthetic_split_and_folds():
    lab = _synthetic_labels()
    tr, ho = make_holdout(lab, save=False)
    _check_split(lab, tr, ho)
    folds = make_folds(lab.loc[tr], save=False)
    assert set(folds.index) == set(tr)
    full = group_counts(lab.loc[tr])
    for k in range(folds.max() + 1):
        g = group_counts(lab.loc[folds.index[folds == k]])
        assert (g - full / (folds.max() + 1)).abs().max() <= 1.0


@pytest.mark.skipif(not (HOLDOUT_IDS_PATH.exists() and FOLDS_PATH.exists()),
                    reason="saved split files not created yet")
def test_saved_split_matches_real_labels():
    from src.data import load_labels
    lab = load_labels("new")
    ho = load_holdout_ids()
    tr = lab.index.difference(ho)
    _check_split(lab, tr, ho)
    assert len(ho) == round(HOLDOUT_FRAC * len(lab))
    folds = load_folds()
    assert set(folds.index) == set(tr), "folds must cover train-dev only"
    # Recreating the split with the fixed seed gives the same IDs
    tr2, ho2 = make_holdout(lab, save=False)
    assert set(ho2) == set(ho)


def test_joint_group_codes():
    assert joint_group([0, 0, 1, 1], [0, 1, 0, 1]).tolist() == [0, 1, 2, 3]
    assert GROUP_NAMES[3] == "female-ADHD"
