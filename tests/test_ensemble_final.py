"""Fold safety of the final-model runner (ensemble.FinalModel / run_final) and fit_final.predict.

Synthetic children and small logistic-regression specs; a spy transformer records which children every fit
(outer, inner threshold folds, chain pass) is given.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import ensemble, features, results
from src.features import BlockSelector
from src.imbalance import THRESHOLD_GRID
from src.spec import ModelSpec

N = 250
STATE = {"fold": -1, "fits": []}


class IndexSpy(TransformerMixin, BaseEstimator):
    """Records the children (index) of every fit, tagged with the current outer fold."""

    def fit(self, X, y=None):
        STATE["fits"].append((STATE["fold"], frozenset(X.index)))
        return self

    def transform(self, X):
        return X


class LastColumnSpy(LogisticRegression):
    """Records the last column of the training matrix of every fit (the chain column when there is one)."""
    seen = []

    def fit(self, X, y, sample_weight=None):
        LastColumnSpy.seen.append(np.asarray(X)[:, -1].copy())
        return super().fit(X, y, sample_weight=sample_weight)


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    ids = pd.Index([f"c{i:03d}" for i in range(N)], name="participant_id")
    X = pd.DataFrame(rng.normal(size=(N, 6)), index=ids, columns=[f"blk__x{i}" for i in range(6)])
    ys = (X["blk__x0"] + rng.normal(0, 1, N) > 0).astype(int).to_numpy()
    ya = ((X["blk__x1"] + 0.5 * ys + rng.normal(0, 1, N)) > 0.3).astype(int).to_numpy()
    folds = pd.Series(np.arange(N) % 5, index=ids, name="fold")
    return X, ya, ys, folds


def spec(name, model=LogisticRegression):
    return ModelSpec(name, ["blk"], lambda: Pipeline([("blocks", BlockSelector(["blk"])), ("spy", IndexSpy()),
                                                      ("sc", StandardScaler()), ("model", model())]))


@pytest.fixture(autouse=True)
def reset():
    STATE.update(fold=-1, fits=[])
    LastColumnSpy.seen = []


def run(X, ya, ys, folds, chain, threshold="nested", fast=False, **kw):
    def make():
        STATE["fold"] += 1
        return ensemble.FinalModel(spec("adhd"), spec("sex"), use_chain=chain, threshold=threshold, fast=fast)
    return ensemble.cross_validate_final(X, ya, ys, folds, make, **kw)


@pytest.mark.parametrize("chain", [False, True])
@pytest.mark.parametrize("threshold", ["fixed", "nested", "joint"])
@pytest.mark.parametrize("fast", [False, True])
def test_no_validation_row_in_any_fit(chain, threshold, fast):
    X, ya, ys, folds = make_data()
    run(X, ya, ys, folds, chain, threshold, fast)
    assert STATE["fits"], "spy never called"
    for k, seen in STATE["fits"]:
        valid = set(X.index[folds.to_numpy() == k])
        assert not (seen & valid), f"fold {k}: {len(seen & valid)} validation children were used in a fit"
        assert len(seen) < N
    assert {k for k, _ in STATE["fits"]} == set(range(5))


def test_train_fraction_subsamples_training_rows_only():
    X, ya, ys, folds = make_data()
    fr, _ = run(X, ya, ys, folds, chain=True, train_fraction=0.5)
    assert all(f["n_train"] == round(0.5 * (N - f["n_valid"])) or abs(f["n_train"] - 0.5 * (N - f["n_valid"])) <= 1
               for f in fr)
    for k, seen in STATE["fits"]:
        assert not (seen & set(X.index[folds.to_numpy() == k]))


def test_nochain_equals_shared_harness():
    """Without the chain the runner is the harness's own nested-threshold loop."""
    from src import cv
    X, ya, ys, folds = make_data()
    fr1, o1 = ensemble.cross_validate_final(X, ya, ys, folds, lambda: ensemble.FinalModel(
        spec("a"), spec("s"), use_chain=False))
    fr2, o2 = cv.cross_validate_specs(X, ya, ys, folds, spec("a"), spec("s"), sample_weight="2x", threshold="nested")
    assert np.allclose(o1["p_adhd"], o2["p_adhd"]) and np.allclose(o1["p_sex"], o2["p_sex"])
    assert [f["t_adhd"] for f in fr1] == [f["t_adhd"] for f in fr2]
    assert [f["t_sex"] for f in fr1] == [f["t_sex"] for f in fr2]


def test_chain_column_is_calibrated_oof_probability_not_the_label():
    X, ya, ys, folds = make_data()
    adhd = ModelSpec("a", ["blk"], lambda: Pipeline([("blocks", BlockSelector(["blk"])), ("sc", StandardScaler()),
                                                     ("model", LastColumnSpy())]))
    m = ensemble.FinalModel(adhd, spec("sex"), use_chain=True).fit(X, ya, ys)
    chain_col = LastColumnSpy.seen[0]                       # the final (outer) ADHD fit comes first
    expected = m.calibrator_.transform(m.oof_["p_sex"].to_numpy())
    assert np.allclose(chain_col, expected)
    assert not np.allclose(chain_col, ys) and set(np.unique(chain_col)) - {0.0, 1.0}


def test_fit_final_predict(monkeypatch):
    X, ya, ys, _ = make_data()
    calls = []
    monkeypatch.setattr(ensemble, "_resolve", lambda *a, **k: (spec("adhd"), spec("sex"), True, []))
    monkeypatch.setattr(features, "load_features", lambda blocks, split="train": calls.append(("load", split)) or X)
    monkeypatch.setattr(features, "get_labels", lambda idx, confirm_final_scoring=False: (
        pd.Series(ya, index=idx), pd.Series(ys, index=idx)))
    monkeypatch.setattr(features, "load_holdout", lambda *a, **k: pytest.fail("fit_final must not load held-out"))
    model = ensemble.fit_final()
    assert calls == [("load", "train")]
    n_fits = len(STATE["fits"])
    new = X.iloc[:40].copy()
    new.index = pd.Index([f"new{i}" for i in range(40)], name="participant_id")
    out = model.predict(new)
    assert len(STATE["fits"]) == n_fits, "predict must not refit"
    assert list(out.columns) == ["p_adhd", "p_sex", "pred_adhd", "pred_sex"] and (out.index == new.index).all()
    assert out[["p_adhd", "p_sex"]].apply(lambda c: c.between(0, 1).all()).all()
    assert (out["pred_adhd"] == (out["p_adhd"] >= model.t_adhd_)).all()
    assert (out["pred_sex"] == (out["p_sex"] >= model.t_sex_)).all()
    assert model.t_adhd_ in THRESHOLD_GRID and model.t_sex_ in THRESHOLD_GRID
    assert len(model.oof_) == N and model.oof_.notna().all().all()       # thresholds came from OOF of the train rows


def test_run_final_options(monkeypatch, tmp_path):
    X, ya, ys, folds = make_data()
    monkeypatch.setattr(ensemble, "_resolve", lambda *a, **k: (spec("adhd"), spec("sex"), True, []))
    out = ensemble.run_final("T-final", X=X, folds=folds, labels=(ya, ys), save=False, verbose=False)
    assert set(out) >= {"folds", "oof", "row", "mean", "sd", "seconds", "peak_mb"}
    assert len(out["folds"]) == 5 and len(out["oof"]) == N and not results.row_path("T-final").exists()
    perm = np.random.default_rng(1).permutation(N)
    out2 = ensemble.run_final("T-final", X=X, folds=folds, labels=(ya[perm], ys[perm]), save=False, verbose=False)
    assert out2["mean"]["score"] != out["mean"]["score"]
    sub = ensemble.run_final("T-final", X=X, folds=folds, labels=(ya, ys), train_fraction=0.4, save=False,
                             verbose=False, threshold="fixed")
    assert all(f["n_train"] < 0.5 * N for f in sub["folds"])
    assert {f["t_adhd"] for f in sub["folds"]} == {0.5}


def test_stack_never_sees_validation_rows_and_predicts():
    X, ya, ys, folds = make_data()

    def make():
        STATE["fold"] += 1
        return ensemble.StackFinalModel([spec("a1"), spec("a2")], [spec("s1"), spec("s2")])
    fr, oof = ensemble.cross_validate_final(X, ya, ys, folds, make)
    assert len(fr) == 5 and len(oof) == N and oof[["p_adhd", "p_sex"]].notna().all().all()
    for k, seen in STATE["fits"]:
        assert not (seen & set(X.index[folds.to_numpy() == k]))
    assert {k for k, _ in STATE["fits"]} == set(range(5))


def test_persex_thresholds_maximise_overall_f1():
    from src.metrics import weighted_f1
    rng = np.random.default_rng(3)
    n = 300
    y = (rng.random(n) < 0.7).astype(int)
    p = np.clip(0.5 * y + rng.normal(0.3, 0.2, n), 0, 1)
    f = rng.random(n) < 0.4
    w = np.where(rng.random(n) < 0.1, 2.0, 1.0)
    t_f, t_m, best = ensemble.tune_persex_thresholds(y, f, p, w)
    pred = np.where(f, p >= t_f, p >= t_m).astype(int)
    assert abs(weighted_f1(y, pred, w) - best) < 1e-12
    single = max(weighted_f1(y, (p >= t).astype(int), w) for t in THRESHOLD_GRID)
    assert best >= single - 1e-12                       # two thresholds can only match or beat one
