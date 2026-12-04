"""Imbalance helpers (H3, H4, H6, H7) on small synthetic data."""
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.imbalance import (THRESHOLD_GRID, balanced_class_weights, make_balanced_rf, make_easy_ensemble,
                           make_smote_pipeline, make_undersampling_pipeline, nested_threshold,
                           scale_pos_weight, tune_joint_thresholds, tune_threshold)
from src.metrics import project_score


def test_class_weights():
    y = np.array([1, 1, 1, 0])
    cw = balanced_class_weights(y)
    assert cw[0] == pytest.approx(2.0) and cw[1] == pytest.approx(4 / 6)
    assert scale_pos_weight(y) == pytest.approx(1 / 3)
    assert scale_pos_weight(y, [1, 1, 2, 1]) == pytest.approx(1 / 4)


def test_tune_threshold_finds_separating_cut():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.35, 0.6, 0.9])
    t, f = tune_threshold(y, p)
    assert f == pytest.approx(1.0) and 0.30 < t <= 0.35
    assert THRESHOLD_GRID[0] == 0.2 and THRESHOLD_GRID[-1] == 0.8 and len(THRESHOLD_GRID) == 61


def test_joint_thresholds_score_matches_project_score():
    rng = np.random.default_rng(0)
    ya, ys = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    pa = np.clip(ya * 0.3 + rng.random(200) * 0.7, 0, 1)
    ps = np.clip(ys * 0.3 + rng.random(200) * 0.7, 0, 1)
    ta, ts, best = tune_joint_thresholds(ya, ys, pa, ps)
    assert best == pytest.approx(project_score(ya, ys, pa, ps, ta, ts))
    assert best >= project_score(ya, ys, pa, ps)


def test_nested_threshold_runs_and_covers_every_row():
    X, y = make_classification(200, 8, weights=[0.3], random_state=0)
    outer = list(StratifiedKFold(4, shuffle=True, random_state=0).split(X, y))
    res = nested_threshold(LogisticRegression(max_iter=500), X, y, outer_cv=outer, inner_splits=3)
    assert len(res["thresholds"]) == 4
    assert not np.isnan(res["oof_proba"]).any() and set(res["oof_pred"]) <= {0, 1}


@pytest.mark.parametrize("builder", [
    lambda: make_undersampling_pipeline(LogisticRegression(max_iter=500)),
    lambda: make_easy_ensemble(n_estimators=3),
    lambda: make_balanced_rf(n_estimators=20),
    lambda: make_smote_pipeline(LogisticRegression(max_iter=500)),
    lambda: make_smote_pipeline(LogisticRegression(max_iter=500), method="adasyn"),
])
def test_resampling_builders_in_cv(builder):
    X, y = make_classification(150, 6, weights=[0.3], random_state=1)
    s = cross_val_score(builder(), X, y, cv=3, scoring="f1", error_score="raise")
    assert np.isfinite(s).all()
