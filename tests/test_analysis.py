"""Analysis helpers on synthetic data only (no real labels, no held-out children)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import analysis, results
from src.cv import joint_group, make_folds
from src.features import BlockSelector
from src.metrics import project_score
from src.spec import ModelSpec


def _labels(n=400, seed=0):
    rng = np.random.default_rng(seed)
    ya = (rng.random(n) < 0.65).astype(int)
    ys = (rng.random(n) < 0.35).astype(int)
    return ya, ys, rng


def test_bootstrap_ci_brackets_estimate_and_is_reproducible():
    ya, ys, rng = _labels()
    pa = np.clip(ya * 0.5 + rng.normal(0.25, 0.25, len(ya)), 0, 1)
    ps = np.clip(ys * 0.3 + rng.normal(0.3, 0.25, len(ys)), 0, 1)
    r1 = analysis.bootstrap_ci(ya, ys, pa, ps, n=300, seed=7)
    r2 = analysis.bootstrap_ci(ya, ys, pa, ps, n=300, seed=7)
    assert r1 == r2
    est = project_score(ya, ys, pa, ps)
    assert r1["score"]["estimate"] == pytest.approx(est)
    assert r1["score"]["lo"] <= est <= r1["score"]["hi"]
    fem = (ya == 1) & (ys == 1)
    assert r1["female_adhd_recall"]["estimate"] == pytest.approx(np.mean(pa[fem] >= 0.5))
    assert r1["female_adhd_recall"]["lo"] <= r1["female_adhd_recall"]["hi"]
    assert 0 <= r1["female_adhd_recall"]["lo"] and r1["female_adhd_recall"]["hi"] <= 1


def test_bootstrap_ci_narrows_with_more_data_and_handles_perfect_predictions():
    ya, ys, _ = _labels(2000)
    perfect = analysis.bootstrap_ci(ya, ys, ya, ys, n=100)
    assert perfect["score"]["lo"] == perfect["score"]["hi"] == pytest.approx(1.0)
    rng = np.random.default_rng(3)
    small = slice(0, 200)
    noisy_a = np.where(rng.random(len(ya)) < 0.8, ya, 1 - ya)
    noisy_s = np.where(rng.random(len(ys)) < 0.8, ys, 1 - ys)
    w_small = analysis.bootstrap_ci(ya[small], ys[small], noisy_a[small], noisy_s[small], n=300)
    w_big = analysis.bootstrap_ci(ya, ys, noisy_a, noisy_s, n=300)
    assert (w_big["score"]["hi"] - w_big["score"]["lo"]) < (w_small["score"]["hi"] - w_small["score"]["lo"])


def test_bootstrap_ci_length_mismatch():
    with pytest.raises(ValueError):
        analysis.bootstrap_ci([0, 1], [0, 1], [0.2], [0.3, 0.4])


def test_corrected_ttest_formula_and_wider_than_uncorrected():
    d = np.array([0.02, 0.03, 0.01, 0.04, 0.02])
    r = analysis.corrected_ttest_from_diffs(d, n_train=776, n_test=194)
    se = np.sqrt((1 / 5 + 194 / 776) * d.var(ddof=1))
    assert r["t"] == pytest.approx(d.mean() / se)
    assert r["p_value"] == pytest.approx(2 * stats.t.sf(abs(r["t"]), 4))
    assert r["p_value"] > r["p_uncorrected"]
    assert r["ci95_lo"] < r["mean_diff"] < r["ci95_hi"]


def test_corrected_ttest_degenerate_cases():
    assert analysis.corrected_ttest_from_diffs([0, 0, 0], 8, 2)["p_value"] == 1.0
    same_sign = analysis.corrected_ttest_from_diffs([0.1, 0.1, 0.1], 8, 2)
    assert same_sign["p_value"] == 0.0 and np.isinf(same_sign["t"])
    with pytest.raises(ValueError):
        analysis.corrected_ttest_from_diffs([0.1], 8, 2)


def _fake_row(exp_id, scores):
    folds = [results.fold_metrics([1, 0, 1, 0], [0, 1, 0, 1], [0.9, 0.1, 0.8, 0.2], [0.2, 0.9, 0.1, 0.8],
                                  fold=k, n_train=776, n_valid=194) for k in range(5)]
    for f, s in zip(folds, scores):
        f["score"] = s
    return results.make_row(exp_id, "A", "both", "synthetic", folds)


def test_corrected_paired_ttest_from_saved_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "ROWS_DIR", tmp_path)
    results.save_row(_fake_row("T1", [0.60, 0.62, 0.61, 0.63, 0.60]))
    results.save_row(_fake_row("T2", [0.58, 0.60, 0.60, 0.60, 0.59]))
    r = analysis.corrected_paired_ttest("T1", "T2")
    assert r["mean_diff"] == pytest.approx(0.6120 - 0.5940)
    assert r["df"] == 4 and 0 < r["p_value"] < 1
    rev = analysis.corrected_paired_ttest("T2", "T1")
    assert rev["mean_diff"] == pytest.approx(-r["mean_diff"]) and rev["p_value"] == pytest.approx(r["p_value"])


def _synth_data(n=300, seed=0, signal=True):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=[f"meta_clean__m{i}" for i in range(3)],
                     index=pd.Index([f"c{i:04d}" for i in range(n)], name="participant_id"))
    ya = ((X["meta_clean__m0"] + 0.7 * rng.normal(size=n)) > -0.3).astype(int).to_numpy() if signal \
        else (rng.random(n) < 0.6).astype(int)
    ys = ((X["meta_clean__m1"] + 0.7 * rng.normal(size=n)) > 0.4).astype(int).to_numpy() if signal \
        else (rng.random(n) < 0.35).astype(int)
    labels = pd.DataFrame({"ADHD_Outcome": ya, "Sex_F": ys}, index=X.index)
    folds = make_folds(labels, save=False)
    X["meta_clean__Basic_Demos_Study_Site"] = rng.choice([1, 2, 3, 4], n, p=[0.3, 0.1, 0.3, 0.3])
    return X, ya, ys, folds


def _lr_spec(name="lr"):
    return ModelSpec(name, ["meta_clean"], lambda: Pipeline([
        ("blocks", BlockSelector(["meta_clean"])), ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))]))


def test_permutation_test_signal_vs_noise():
    s = _lr_spec()
    sig = analysis.permutation_test(s, s, n_perm=12, threshold="fixed", data=_synth_data(signal=True))
    assert sig["p_value"]["score"] == pytest.approx(1 / 13)       # beats every permutation
    assert sig["observed"]["score"] > sig["null_mean"]["score"]
    noise = analysis.permutation_test(s, s, n_perm=12, threshold="fixed", data=_synth_data(signal=False))
    assert noise["p_value"]["score"] > 0.1
    assert set(sig["p_value"]) == {"f1_adhd", "f1_sex", "score"}


def test_permutation_test_is_reproducible():
    s, d = _lr_spec(), _synth_data()
    a = analysis.permutation_test(s, s, n_perm=4, threshold="fixed", data=d, seed=3)
    b = analysis.permutation_test(s, s, n_perm=4, threshold="fixed", data=d, seed=3)
    assert a == b


def test_repeated_cv_shapes_and_distinct_repeats():
    s, d = _lr_spec(), _synth_data()
    df = analysis.repeated_cv(s, s, n_repeats=3, threshold="fixed", data=d)
    assert len(df) == 15 and sorted(df["repeat"].unique()) == [0, 1, 2]
    assert (df.groupby("repeat")["n_valid"].sum() == len(d[1])).all()   # each repeat covers every child once
    assert df.groupby("repeat")["score"].mean().nunique() == 3


def test_leave_one_site_out_one_row_per_site():
    s, d = _lr_spec(), _synth_data()
    df = analysis.leave_one_site_out(s, s, threshold="fixed", data=d)
    assert sorted(df["site"]) == [1, 2, 3, 4]
    assert df["n_valid"].sum() == len(d[1])
    site = d[0]["meta_clean__Basic_Demos_Study_Site"]
    assert df.set_index("site")["n_valid"].to_dict() == site.value_counts().to_dict()


def test_learning_curve_sizes_and_fixed_validation():
    s, d = _lr_spec(), _synth_data()
    per, summ = analysis.learning_curve_project(s, s, sizes=(0.25, 0.5, 1.0), threshold="fixed", data=d)
    assert len(per) == 15 and len(summ) == 3
    tr = per.groupby("frac")["n_train"].mean()
    assert tr[0.25] < tr[0.5] < tr[1.0]
    assert per["n_valid"].nunique() <= 2                       # validation folds are not subsampled
    # fraction 1.0 equals the ordinary CV
    from src.cv import cross_validate_specs
    rows, _ = cross_validate_specs(d[0], d[1], d[2], d[3], s, s, sample_weight="2x", threshold="fixed")
    full = per[per["frac"] == 1.0].sort_values("fold")["score"].to_numpy()
    assert np.allclose(full, [r["score"] for r in rows])


def test_drift_table_reads_eda_summary(tmp_path):
    import json
    js = {"ks_drift": [{"column": "a", "ks_stat": 0.5, "p_value": 0.0, "median_train": 1, "median_test": 2,
                        "missing_train": 0.0, "missing_test": 0.1}],
          "chi2_drift": [{"column": "b", "chi2": 10.0, "p_value": 0.01, "cramers_v": 0.3,
                          "levels_only_in_test": [5]}],
          "adversarial_auc": {"all": {"mean": 0.9, "folds": [0.9]}}, "adversarial_top20": {"all": ["a"]}}
    p = tmp_path / "s.json"
    p.write_text(json.dumps(js))
    t = analysis.drift_table(p)
    assert list(t["test"]) == ["ks", "chi2", "adversarial_auc"] and len(t) == 3


# ---- cv_fn hook and checkpoints (used to run the analyses on the frozen final model) ----
def _cv_fn(spec):
    from src.cv import cross_validate_specs

    def fn(X, ya, ys, folds):
        return cross_validate_specs(X, ya, ys, folds, spec, spec, sample_weight="2x", threshold="fixed")
    return fn


def test_cv_fn_gives_the_same_results_as_the_specs():
    s, d = _lr_spec(), _synth_data()
    a = analysis.permutation_test(s, s, n_perm=3, threshold="fixed", data=d, seed=5)
    b = analysis.permutation_test(None, None, n_perm=3, data=d, seed=5, cv_fn=_cv_fn(s))
    drop = lambda r: {k: v for k, v in r.items() if k not in ("threshold", "sample_weight")}  # noqa: E731
    assert drop(a) == drop(b)
    r1 = analysis.repeated_cv(s, s, n_repeats=2, threshold="fixed", data=d)
    r2 = analysis.repeated_cv(None, None, n_repeats=2, data=d, cv_fn=_cv_fn(s))
    pd.testing.assert_frame_equal(r1.drop(columns="fit_seconds"), r2.drop(columns="fit_seconds"))
    l1 = analysis.leave_one_site_out(s, s, threshold="fixed", data=d)
    l2 = analysis.leave_one_site_out(None, None, data=d, cv_fn=_cv_fn(s))
    pd.testing.assert_frame_equal(l1.drop(columns="fit_seconds"), l2.drop(columns="fit_seconds"))
    p1, _ = analysis.learning_curve_project(s, s, sizes=(0.5, 1.0), threshold="fixed", data=d)
    p2, _ = analysis.learning_curve_project(None, None, sizes=(0.5, 1.0), data=d, cv_fn=_cv_fn(s))
    pd.testing.assert_frame_equal(p1, p2)


def test_permutation_checkpoint_resumes_to_the_same_answer(tmp_path):
    s, d = _lr_spec(), _synth_data()
    full = analysis.permutation_test(s, s, n_perm=5, threshold="fixed", data=d, seed=2)
    ck = tmp_path / "perm.json"
    analysis.permutation_test(s, s, n_perm=5, threshold="fixed", data=d, seed=2, checkpoint=ck)
    saved = json.loads(ck.read_text())
    saved["null"] = {k: v[:2] for k, v in saved["null"].items()}        # pretend it stopped after 2 permutations
    ck.write_text(json.dumps(saved))
    resumed = analysis.permutation_test(s, s, n_perm=5, threshold="fixed", data=d, seed=2, checkpoint=ck)
    assert resumed == full


def test_repeated_cv_checkpoint_skips_finished_repeats(tmp_path):
    s, d = _lr_spec(), _synth_data()
    ck = tmp_path / "rep.csv"
    full = analysis.repeated_cv(s, s, n_repeats=3, threshold="fixed", data=d, seed=9, checkpoint=ck)
    part = pd.read_csv(ck)
    part[part["repeat"] < 2].to_csv(ck, index=False)                    # pretend repeat 2 never finished
    again = analysis.repeated_cv(s, s, n_repeats=3, threshold="fixed", data=d, seed=9, checkpoint=ck)
    pd.testing.assert_frame_equal(full.drop(columns="fit_seconds"), again.drop(columns="fit_seconds"))
