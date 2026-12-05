"""Tests for the shared experiment harness (features, spec, run_cv, results) on a small synthetic dataset.

The synthetic dataset is written to a temporary directory in the same layout as data/processed, and the
module-level paths of src.cv / src.features / src.results are redirected to it, so no real data and no
real result files are touched.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import cv, features, results
from src.config import ID_COL, SEED
from src.cv import cross_validate_specs, run_cv
from src.features import BlockSelector
from src.spec import ModelSpec

N = 300


@pytest.fixture()
def synth(tmp_path, monkeypatch):
    """Synthetic train/holdout split with two feature blocks, labels, folds; paths redirected."""
    rng = np.random.default_rng(0)
    ids = np.array([f"c{i:04d}" for i in range(N)])
    meta = pd.DataFrame(rng.normal(size=(N, 6)), index=pd.Index(ids, name=ID_COL),
                        columns=[f"m{i}" for i in range(6)])
    stats = pd.DataFrame(rng.normal(size=(N, 4)).astype("float32"), index=meta.index,
                         columns=[f"s{i}" for i in range(4)])
    adhd = (meta["m0"] + 0.8 * rng.normal(size=N) > -0.4).astype(int)
    sex = (meta["m1"] + 0.8 * rng.normal(size=N) > 0.4).astype(int)
    labels = pd.DataFrame({"ADHD_Outcome": adhd, "Sex_F": sex})
    group = 2 * adhd + sex
    holdout = pd.Index(sorted(rng.choice(ids, size=N // 5, replace=False)), name=ID_COL)
    train_ids = pd.Index(sorted(set(ids) - set(holdout)), name=ID_COL)
    folds = cv.make_folds(labels.loc[train_ids], save=False)

    proc = tmp_path / "processed"
    proc.mkdir()
    meta.to_parquet(proc / "meta_clean_train.parquet")
    stats.to_parquet(proc / "node_stats_train.parquet")
    labels.to_parquet(proc / "labels_train.parquet")
    pd.DataFrame({ID_COL: holdout}).to_csv(tmp_path / "holdout_ids.csv", index=False)
    folds.reset_index().to_csv(tmp_path / "folds.csv", index=False)
    monkeypatch.setattr(features, "PROCESSED_DIR", proc)
    monkeypatch.setattr(cv, "HOLDOUT_IDS_PATH", tmp_path / "holdout_ids.csv")
    monkeypatch.setattr(cv, "FOLDS_PATH", tmp_path / "folds.csv")
    monkeypatch.setattr(results, "ROWS_DIR", tmp_path / "rows")
    monkeypatch.setattr(results, "OOF_DIR", tmp_path / "oof")
    assert group.nunique() == 4
    return {"holdout": holdout, "train_ids": train_ids, "labels": labels, "tmp": tmp_path}


def _lr_spec(name="lr", blocks=("meta_clean",)):
    blocks = list(blocks)
    return ModelSpec(name, blocks, lambda: Pipeline([
        ("blocks", BlockSelector(blocks)), ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=500, random_state=SEED))]), notes="test")


def _lgbm_spec():
    blocks = ["meta_clean", "node_stats"]
    return ModelSpec("lgbm", blocks, lambda: Pipeline([
        ("blocks", BlockSelector(blocks)),
        ("model", LGBMClassifier(n_estimators=30, random_state=SEED, n_jobs=2, deterministic=True,
                                 force_row_wise=True, verbose=-1))]))


# ------------------------------------------------------------------ features
def test_load_features_excludes_holdout_and_prefixes(synth):
    X = features.load_features(["meta_clean", "node_stats"])
    assert X.index.equals(synth["train_ids"])
    assert not X.index.isin(synth["holdout"]).any()
    assert all(c.startswith(("meta_clean__", "node_stats__")) for c in X.columns)
    assert X.shape == (len(synth["train_ids"]), 10)


def test_holdout_needs_explicit_confirmation(synth):
    with pytest.raises(PermissionError):
        features.load_holdout(["meta_clean"])
    with pytest.raises(PermissionError):
        features.get_labels(synth["holdout"])
    H = features.load_holdout(["meta_clean"], confirm_final_scoring=True)
    assert H.index.equals(synth["holdout"])
    ya, ys = features.get_labels(synth["holdout"], confirm_final_scoring=True)
    assert len(ya) == len(ys) == len(synth["holdout"])


def test_get_labels_and_folds(synth):
    idx = synth["train_ids"]
    ya, ys = features.get_labels(idx)
    assert ya.index.equals(idx) and set(ya) <= {0, 1} and set(ys) <= {0, 1}
    f = features.get_folds(idx)
    assert sorted(f.unique()) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        features.get_folds(synth["holdout"])


def test_unknown_block_and_string_blocks_rejected(synth):
    with pytest.raises(ValueError):
        features.load_features(["nope"])
    with pytest.raises(TypeError):
        features.load_features("meta_clean")


def test_block_selector_strips_prefix_and_clones(synth):
    X = features.load_features(["meta_clean", "node_stats"])
    sel = BlockSelector(["node_stats"])
    out = clone(sel).fit_transform(X)
    assert list(out.columns) == ["s0", "s1", "s2", "s3"]
    np.testing.assert_array_equal(out.to_numpy(), X.filter(like="node_stats__").to_numpy())
    with pytest.raises(ValueError):
        BlockSelector(["edges_raw"]).fit(X)                      # block not in the frame


def test_block_selector_rejects_colliding_blocks():
    cols = ["edges_raw__a", "edges_raw__b", "edges_fisherz__a", "edges_fisherz__b"]
    X = pd.DataFrame(np.zeros((3, 4)), columns=cols)
    with pytest.raises(ValueError, match="share column names"):
        BlockSelector(["edges_raw", "edges_fisherz"]).fit(X)
    assert list(BlockSelector(["edges_fisherz"]).fit_transform(X).columns) == ["a", "b"]


# ------------------------------------------------------------------ spec contract
def test_spec_contract_checks():
    _lr_spec().check()
    with pytest.raises(ValueError):
        ModelSpec("bad", ["meta_clean"], lambda: LogisticRegression()).check()
    with pytest.raises(ValueError):
        ModelSpec("bad", ["node_stats"], lambda: Pipeline([("blocks", BlockSelector(["meta_clean"])),
                                                           ("m", LogisticRegression())])).check()
    shared = Pipeline([("blocks", BlockSelector(["meta_clean"])), ("m", LogisticRegression())])
    with pytest.raises(ValueError, match="same object"):
        ModelSpec("shared", ["meta_clean"], lambda: shared).check()


# ------------------------------------------------------------------ run_cv
def test_run_cv_writes_row_and_oof(synth, capsys):
    res = run_cv("T1", "A", "test row", _lr_spec(), _lr_spec("lr2"), focus="both", verbose=False)
    res.summary()
    line = capsys.readouterr().out
    assert "±" in line and line.startswith("T1")

    row = json.loads((synth["tmp"] / "rows" / "T1.json").read_text())
    assert {"exp_id", "owner", "focus", "description", "specs", "settings", "git", "timestamp",
            "folds", "mean", "sd"} <= set(row)
    assert row["exp_id"] == "T1" and row["owner"] == "A" and row["focus"] == "both"
    assert row["specs"]["adhd"]["name"] == "lr" and row["specs"]["sex"]["name"] == "lr2"
    assert len(row["folds"]) == 5
    for k in ("f1_adhd", "f1_sex", "score", "acc_adhd", "acc_sex", "brier_adhd", "brier_sex",
              "t_adhd", "t_sex", "fit_seconds"):
        assert k in row["folds"][0] and k in row["mean"] and k in row["sd"]
    assert row["mean"]["score"] == pytest.approx((row["mean"]["f1_adhd"] + row["mean"]["f1_sex"]) / 2)
    assert row["git"]["commit"]

    oof = pd.read_csv(synth["tmp"] / "oof" / "T1.csv")
    assert list(oof.columns) == [ID_COL, "fold", "p_adhd", "p_sex", "pred_adhd", "pred_sex"]
    assert len(oof) == len(synth["train_ids"]) and oof[ID_COL].is_unique
    assert results.load_oof("T1").index.equals(pd.Index(sorted(synth["train_ids"]), name=ID_COL))


def test_no_holdout_id_in_oof(synth):
    run_cv("T2", "A", "holdout check", _lr_spec(), _lgbm_spec(), threshold="nested", verbose=False)
    oof = results.load_oof("T2")
    assert not oof.index.isin(synth["holdout"]).any()
    assert set(oof.index) == set(synth["train_ids"])


def test_refuses_to_overwrite_unless_asked(synth):
    run_cv("T3", "A", "first", _lr_spec(), _lr_spec(), verbose=False)
    with pytest.raises(FileExistsError):
        run_cv("T3", "A", "second", _lr_spec(), _lr_spec(), verbose=False)
    run_cv("T3", "A", "second", _lr_spec(), _lr_spec(), overwrite=True, verbose=False)
    assert results.load_rows(["T3"])[0]["description"] == "second"


def test_save_false_writes_nothing(synth):
    run_cv("T4", "A", "nothing", _lr_spec(), _lr_spec(), save=False, verbose=False)
    assert not (synth["tmp"] / "rows").exists() and not (synth["tmp"] / "oof").exists()


@pytest.mark.parametrize("make_specs", [lambda: (_lr_spec(), _lr_spec("b")), lambda: (_lgbm_spec(), _lr_spec())],
                         ids=["logreg", "lightgbm"])
@pytest.mark.parametrize("threshold,weight", [("fixed", "none"), ("nested", "2x"), ("joint", "2x")])
def test_two_identical_runs_give_identical_scores(synth, make_specs, threshold, weight):
    a = run_cv("DET-a", "A", "run a", *make_specs(), threshold=threshold, sample_weight=weight,
               save=False, verbose=False)
    b = run_cv("DET-b", "A", "run b", *make_specs(), threshold=threshold, sample_weight=weight,
               save=False, verbose=False)
    assert a.row["mean"]["score"] == b.row["mean"]["score"]
    for fa, fb in zip(a.row["folds"], b.row["folds"]):
        for k in ("f1_adhd", "f1_sex", "brier_adhd", "t_adhd", "t_sex"):
            assert fa[k] == fb[k]
    pd.testing.assert_frame_equal(a.oof, b.oof)


@pytest.mark.parametrize("mode", ["nested", "joint"])
def test_tuned_thresholds_ignore_the_validation_fold(synth, mode):
    """Perturbing the validation rows of fold 0 (features and labels) must not change the thresholds
    chosen for fold 0: they come from the outer training rows only."""
    X = features.load_features(["meta_clean"])
    ya, ys = features.get_labels(X.index)
    folds = features.get_folds(X.index)
    kw = dict(sample_weight="2x", threshold=mode)
    base, _ = cross_validate_specs(X, ya, ys, folds, _lr_spec(), _lr_spec("b"), **kw)

    va = (folds == 0).to_numpy()
    rng = np.random.default_rng(1)
    X2, ya2, ys2 = X.copy(), ya.copy(), ys.copy()
    X2.loc[va] = rng.normal(5, 3, size=(va.sum(), X.shape[1]))
    ya2[va], ys2[va] = 1 - ya2[va], 1 - ys2[va]
    pert, _ = cross_validate_specs(X2, ya2, ys2, folds, _lr_spec(), _lr_spec("b"), **kw)

    f0 = lambda rows: next(r for r in rows if r["fold"] == 0)  # noqa: E731
    assert (f0(base)["t_adhd"], f0(base)["t_sex"]) == (f0(pert)["t_adhd"], f0(pert)["t_sex"])
    assert f0(base)["f1_adhd"] != f0(pert)["f1_adhd"]            # the perturbation did change fold 0
    # the thresholds are really tuned (not the 0.5 default) and recorded per fold
    assert any(r[k] != 0.5 for r in base for k in ("t_adhd", "t_sex"))
    assert len({(r["t_adhd"], r["t_sex"]) for r in base}) >= 1 and len(base) == 5


def test_fixed_thresholds_are_used(synth):
    res = run_cv("T5", "A", "fixed", _lr_spec(), _lr_spec(), fixed_thresholds=(0.3, 0.7), save=False,
                 verbose=False)
    assert all(f["t_adhd"] == 0.3 and f["t_sex"] == 0.7 for f in res.row["folds"])
    oof = res.oof
    assert (oof["pred_adhd"] == (oof["p_adhd"] >= 0.3).astype(int)).all()
    assert (oof["pred_sex"] == (oof["p_sex"] >= 0.7).astype(int)).all()


def test_sample_weight_2x_reaches_final_estimator_for_both_targets(synth):
    seen = []

    class Spy(ClassifierMixin, BaseEstimator):
        def fit(self, X, y, sample_weight=None):
            seen.append(None if sample_weight is None else np.unique(sample_weight))
            self.classes_ = np.array([0, 1])
            self.p_ = float(np.average(y, weights=sample_weight))
            return self

        def predict_proba(self, X):
            return np.tile([1 - self.p_, self.p_], (len(X), 1))

    blocks = ["meta_clean"]
    spy = ModelSpec("spy", blocks, lambda: Pipeline([("blocks", BlockSelector(blocks)), ("model", Spy())]))
    run_cv("T6", "A", "weights", spy, spy, sample_weight="2x", save=False, verbose=False)
    assert len(seen) == 10 and all(set(w) == {1.0, 2.0} for w in seen)      # 5 folds x 2 targets
    seen.clear()
    run_cv("T6", "A", "no weights", spy, spy, sample_weight="none", save=False, verbose=False)
    assert seen == [None] * 10


def test_sample_weight_on_estimator_without_support_is_an_error(synth):
    from sklearn.neighbors import KNeighborsClassifier
    blocks = ["meta_clean"]
    knn = ModelSpec("knn", blocks, lambda: Pipeline([("blocks", BlockSelector(blocks)),
                                                     ("model", KNeighborsClassifier())]))
    with pytest.raises(ValueError, match="sample_weight"):
        run_cv("T7", "A", "knn", knn, knn, sample_weight="2x", save=False, verbose=False)


def test_extra_features_block(synth):
    extra = pd.DataFrame({"z": np.arange(N, dtype=float)}, index=[f"c{i:04d}" for i in range(N)])
    blocks = ["meta_clean", "mine"]
    spec = ModelSpec("with-extra", blocks, lambda: Pipeline([
        ("blocks", BlockSelector(blocks)), ("model", LogisticRegression(max_iter=300))]))
    res = run_cv("T8", "A", "extra", spec, _lr_spec(), extra_features={"mine": extra}, save=False,
                 verbose=False)
    assert res.row["settings"]["extra_features"] == ["mine"]
    assert set(res.oof[ID_COL]).isdisjoint(set(synth["holdout"]))


def test_bad_arguments(synth):
    with pytest.raises(ValueError):
        run_cv("T9", "A", "x", _lr_spec(), _lr_spec(), focus="both-ish", save=False)
    with pytest.raises(ValueError):
        run_cv("T9", "A", "x", _lr_spec(), _lr_spec(), threshold="optimal", save=False)
    with pytest.raises(ValueError):
        run_cv("../T9", "A", "x", _lr_spec(), _lr_spec(), save=False)


# ------------------------------------------------------------------ results
def test_build_table1(synth):
    run_cv("E2", "A", "second", _lr_spec(), _lr_spec(), verbose=False)
    run_cv("E10", "A", "tenth", _lr_spec(), _lr_spec(), verbose=False)
    run_cv("E1", "A", "first", _lr_spec(), _lr_spec(), verbose=False)
    assert [r["exp_id"] for r in results.load_rows()] == ["E1", "E2", "E10"]     # natural order

    table = results.build_table1(path=synth["tmp"] / "table1.csv", all_rows_path=synth["tmp"] / "all.csv")
    assert list(table.columns) == ["Model", "ADHD F1 (weighted)", "Sex F1 (weighted)",
                                   "Project score (mean of the two)", "ADHD accuracy", "Sex accuracy"]
    assert table["Model"].tolist() == ["E1: first", "E2: second", "E10: tenth"]
    pm = r"^\d\.\d{3} ± \d\.\d{3}$"
    for c in ("ADHD F1 (weighted)", "Sex F1 (weighted)", "Project score (mean of the two)"):
        assert table[c].str.match(pm).all()
    for c in ("ADHD accuracy", "Sex accuracy"):
        assert table[c].str.match(r"^\d\.\d{3}$").all()
    assert pd.read_csv(synth["tmp"] / "table1.csv").shape == (3, 6)
    full = pd.read_csv(synth["tmp"] / "all.csv")
    assert {"exp_id", "f1_adhd_mean", "f1_adhd_sd", "brier_sex_mean", "git_commit"} <= set(full.columns)
    assert len(results.build_table1(["E10"], path=synth["tmp"] / "t2.csv",
                                    all_rows_path=synth["tmp"] / "a2.csv")) == 1


def test_custom_runner_can_write_standard_rows(synth):
    y = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    p = np.array([0.2, 0.8, 0.6, 0.4, 0.7, 0.1, 0.9, 0.3])
    folds = [results.fold_metrics(y, y, p, p, 0.5, 0.5, fit_seconds=1.0, fold=k) for k in range(5)]
    row = results.make_row("CUSTOM", "B", "both", "custom runner", folds, specs={"adhd": {"name": "chain"}})
    results.save_row(row)
    with pytest.raises(FileExistsError):
        results.save_row(row)
    oof = pd.DataFrame({ID_COL: ["a", "b"], "fold": [0, 1], "p_adhd": [0.1, 0.9], "p_sex": [0.2, 0.8],
                        "pred_adhd": [0, 1], "pred_sex": [0, 1]})
    results.save_oof("CUSTOM", oof)
    assert results.load_oof("CUSTOM").shape == (2, 5)
    assert results.load_rows(["CUSTOM"])[0]["mean"]["f1_adhd"] == pytest.approx(row["mean"]["f1_adhd"])
