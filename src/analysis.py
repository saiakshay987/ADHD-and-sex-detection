"""[A] Statistical analysis: bootstrap CI, permutation test, corrected paired t-test, repeated CV,
leave-one-site-out, learning curve, and the train-vs-test drift table.

Everything that fits models reuses ``cv.cross_validate_specs`` (the loop behind ``run_cv``) on the
train-dev children, so these analyses see exactly the same folds, weights and threshold logic as the
Table 1 rows. The held-out set is never loaded.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from src import results
from src.config import N_FOLDS, OUTPUT_DIR, SEED
from src.cv import cross_validate_specs, joint_group
from src.metrics import sample_weights, score_components

SITE_COL = "Basic_Demos_Study_Site"
METRICS = ["f1_adhd", "f1_sex", "score"]


# --------------------------------------------------------------------------------------
# data access (train-dev only)
# --------------------------------------------------------------------------------------
def load_cv_data(*specs, extra_blocks: Sequence[str] = ()):
    """(X, y_adhd, y_sex, folds) for the train-dev children, with the union of the specs' blocks."""
    from src import features
    blocks = list(dict.fromkeys([b for s in specs for b in s.blocks] + list(extra_blocks)))
    X = features.load_features(blocks)
    ya, ys = features.get_labels(X.index)
    return X, ya.to_numpy(), ys.to_numpy(), features.get_folds(X.index)


def _spec_cv(spec_adhd, spec_sex, **kw):
    """The default cross-validation function: ``fn(X, y_adhd, y_sex, folds) -> (fold rows, OOF)`` for two specs.

    Every analysis below takes an optional ``cv_fn`` with this signature instead, so the same permutation,
    repeated-CV, leave-one-site-out and learning-curve code can run any model (for example the frozen final
    model of ``src.ensemble``) without changing it.
    """
    def fn(X, ya, ys, folds):
        return cross_validate_specs(X, ya, ys, folds, spec_adhd, spec_sex, **kw)
    return fn


def _fold_frame(fold_rows) -> pd.DataFrame:
    return pd.DataFrame(fold_rows)


# --------------------------------------------------------------------------------------
# A5: bootstrap confidence intervals
# --------------------------------------------------------------------------------------
def bootstrap_ci(y_adhd, y_sex, p_adhd, p_sex, n: int = 1000, seed: int = SEED, t_adhd: float = 0.5,
                 t_sex: float = 0.5, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CIs (resampling children) of the project score and female-ADHD recall.

    p_adhd / p_sex are probabilities (thresholded at t_adhd / t_sex) or 0/1 predictions.
    Female-ADHD recall = share of children with ADHD=1 and Sex_F=1 that are predicted ADHD.
    Returns {'score': {'estimate','lo','hi'}, 'female_adhd_recall': {...}, 'n_boot', 'n', 'alpha'}.
    Resamples where a quantity is undefined (no female-ADHD child drawn) are skipped for it.
    """
    ya, ys = np.asarray(y_adhd, dtype=int), np.asarray(y_sex, dtype=int)
    pa, ps = np.asarray(p_adhd, dtype=float), np.asarray(p_sex, dtype=float)
    N = len(ya)
    if not (len(ys) == len(pa) == len(ps) == N):
        raise ValueError("y_adhd, y_sex, p_adhd and p_sex must have the same length")
    fem = (ya == 1) & (ys == 1)

    def stats_of(i):
        sc = score_components(ya[i], ys[i], pa[i], ps[i], t_adhd, t_sex)["score"]
        m = fem[i]
        rec = float(np.mean(pa[i][m] >= t_adhd)) if m.any() else np.nan
        return sc, rec

    est = stats_of(np.arange(N))
    rng = np.random.default_rng(seed)
    boots = np.array([stats_of(rng.integers(0, N, N)) for _ in range(n)])
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    out = {"n_boot": int(n), "n": int(N), "alpha": alpha}
    for k, name in enumerate(("score", "female_adhd_recall")):
        lo, hi = np.nanpercentile(boots[:, k], q)
        out[name] = {"estimate": float(est[k]), "lo": float(lo), "hi": float(hi)}
    return out


# --------------------------------------------------------------------------------------
# A7: permutation test
# --------------------------------------------------------------------------------------
def permutation_test(spec_adhd, spec_sex, n_perm: int = 100, *, sample_weight: str = "2x",
                     threshold: str = "nested", data=None, seed: int = SEED,
                     verbose: bool = False, cv_fn=None, checkpoint=None) -> dict:
    """Label-permutation test of the cross-validated scores on the train-dev children.

    Each permutation shuffles the (ADHD, Sex_F) label PAIR across children (the joint label structure,
    the 2x weights and the class balance are preserved; only the link to the features is broken) and
    repeats the whole 5-fold protocol (same fold assignment, weights and threshold mode as the row).
    p = (1 + #{permuted >= observed}) / (n_perm + 1) for the ADHD F1, the Sex_F F1 and the project score
    (mean over folds). The smallest possible p is 1 / (n_perm + 1).

    data : optional (X, y_adhd, y_sex, folds) (default: the train-dev metadata/blocks of the specs).
    cv_fn : optional ``fn(X, y_adhd, y_sex, folds) -> (fold rows, OOF)`` used instead of the two specs (the specs
        may then be None when ``data`` is given). checkpoint : optional JSON path; the observed scores and the null
        scores so far are written after every permutation and a rerun with the same seed continues from there.
    """
    X, ya, ys, folds = data if data is not None else load_cv_data(spec_adhd, spec_sex)
    run = cv_fn or _spec_cv(spec_adhd, spec_sex, sample_weight=sample_weight, threshold=threshold)

    def cv_means(a, s):
        rows, _ = run(X, a, s, folds)
        df = _fold_frame(rows)
        return {m: float(df[m].mean()) for m in METRICS}

    ck = Path(checkpoint) if checkpoint else None
    saved = json.loads(ck.read_text()) if ck is not None and ck.exists() else None
    if saved is not None and (saved["seed"] != seed or saved["n_perm"] != n_perm):
        saved = None
    observed = saved["observed"] if saved else cv_means(ya, ys)
    rng = np.random.default_rng(seed)
    null = {m: np.empty(n_perm) for m in METRICS}
    done = len(saved["null"][METRICS[0]]) if saved else 0
    for m in METRICS:
        null[m][:done] = saved["null"][m] if saved else []
    for b in range(n_perm):
        perm = rng.permutation(len(ya))
        if b < done:
            continue
        res = cv_means(ya[perm], ys[perm])
        for m in METRICS:
            null[m][b] = res[m]
        if ck is not None:
            ck.write_text(json.dumps({"seed": seed, "n_perm": n_perm, "observed": observed,
                                      "null": {m: null[m][:b + 1].tolist() for m in METRICS}}))
        if verbose and (b + 1) % 10 == 0:
            print(f"  permutation {b + 1}/{n_perm}", flush=True)
    return {"observed": observed,
            "p_value": {m: float((1 + np.sum(null[m] >= observed[m])) / (n_perm + 1)) for m in METRICS},
            "null_mean": {m: float(null[m].mean()) for m in METRICS},
            "null_sd": {m: float(null[m].std(ddof=1)) for m in METRICS},
            "null_max": {m: float(null[m].max()) for m in METRICS},
            "n_perm": int(n_perm), "sample_weight": sample_weight, "threshold": threshold}


# --------------------------------------------------------------------------------------
# A8: Nadeau-Bengio corrected resampled t-test
# --------------------------------------------------------------------------------------
def corrected_ttest_from_diffs(d, n_train, n_test) -> dict:
    """Nadeau-Bengio corrected paired t-test on per-fold score differences ``d`` (a - b).

    Variance of the mean is corrected from var(d)/K to (1/K + n_test/n_train) * var(d), because the
    training sets overlap. Two-sided p from Student t with K-1 degrees of freedom.
    """
    d = np.asarray(d, dtype=float)
    K = len(d)
    if K < 2:
        raise ValueError("need at least 2 folds")
    mean = float(d.mean())
    var = 0.0 if np.ptp(d) == 0 else float(d.var(ddof=1))   # identical diffs: avoid float noise
    se_c = float(np.sqrt((1.0 / K + n_test / n_train) * var))
    se_u = float(np.sqrt(var / K))
    if se_c == 0.0:
        t, p = (0.0, 1.0) if mean == 0.0 else (float(np.sign(mean) * np.inf), 0.0)
    else:
        t = mean / se_c
        p = float(2 * stats.t.sf(abs(t), K - 1))
    p_u = float(2 * stats.t.sf(abs(mean / se_u), K - 1)) if se_u > 0 else (1.0 if mean == 0 else 0.0)
    crit = stats.t.ppf(0.975, K - 1)
    return {"mean_diff": mean, "sd_diff": float(np.sqrt(var)), "t": float(t), "df": K - 1, "p_value": p,
            "p_uncorrected": p_u, "ci95_lo": mean - crit * se_c, "ci95_hi": mean + crit * se_c,
            "n_folds": K}


def corrected_paired_ttest(exp_id_a: str, exp_id_b: str, metric: str = "score") -> dict:
    """Nadeau-Bengio corrected paired t-test of two saved rows on their per-fold project scores.

    The difference is a - b (positive: ``exp_id_a`` is better). Both rows must use the same 5 folds.
    """
    a, b = results.load_rows([exp_id_a, exp_id_b])
    fa = pd.DataFrame(a["folds"]).set_index("fold").sort_index()
    fb = pd.DataFrame(b["folds"]).set_index("fold").sort_index()
    if not fa.index.equals(fb.index) or not (fa["n_valid"] == fb["n_valid"]).all():
        raise ValueError(f"{exp_id_a} and {exp_id_b} were not evaluated on the same folds")
    d = fa[metric] - fb[metric]
    res = corrected_ttest_from_diffs(d.to_numpy(), float(fa["n_train"].mean()), float(fa["n_valid"].mean()))
    return {"exp_a": exp_id_a, "exp_b": exp_id_b, "metric": metric,
            "mean_a": float(fa[metric].mean()), "mean_b": float(fb[metric].mean()), **res}


# --------------------------------------------------------------------------------------
# E40: repeated CV, E42: leave-one-site-out, E47: learning curve
# --------------------------------------------------------------------------------------
def repeated_cv(spec_adhd, spec_sex, n_repeats: int = 5, *, sample_weight: str = "2x",
                threshold: str = "nested", data=None, seed: int = SEED, verbose: bool = False,
                cv_fn=None, checkpoint=None) -> pd.DataFrame:
    """RepeatedStratifiedKFold(5, n_repeats) on the joint 4-group label (NOT the shared folds).

    Returns one row per (repeat, fold) with the fold metrics. Not a Table 1 row.
    Note: with the default ``seed`` (SEED, the seed of the shared folds) repeat 0 is the shared 5-fold partition;
    pass another seed for folds that are all new. cv_fn : see ``permutation_test``. checkpoint : optional CSV path;
    finished repeats are written there and skipped on a rerun with the same seed and splits.
    """
    X, ya, ys, _ = data if data is not None else load_cv_data(spec_adhd, spec_sex)
    group = joint_group(ya, ys)
    run = cv_fn or _spec_cv(spec_adhd, spec_sex, sample_weight=sample_weight, threshold=threshold)
    ck = Path(checkpoint) if checkpoint else None
    prev = pd.read_csv(ck) if ck is not None and ck.exists() else None
    have = set(prev["repeat"].astype(int)) if prev is not None else set()
    rskf = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=n_repeats, random_state=seed)
    out, fold_of, rep = ([prev] if prev is not None else []), np.full(len(ya), -1), 0
    for i, (_, va) in enumerate(rskf.split(np.zeros(len(ya)), group)):
        fold_of[va] = i % N_FOLDS
        if (i + 1) % N_FOLDS == 0:
            if rep in have:
                rep, fold_of = rep + 1, np.full(len(ya), -1)
                continue
            folds = pd.Series(fold_of.copy(), index=X.index, name="fold")
            rows, _ = run(X, ya, ys, folds)
            df = _fold_frame(rows)
            df.insert(0, "repeat", rep)
            out.append(df)
            if ck is not None:
                pd.concat(out, ignore_index=True).to_csv(ck, index=False)
            if verbose:
                print(f"  repeat {rep}: score {df['score'].mean():.3f}", flush=True)
            rep, fold_of = rep + 1, np.full(len(ya), -1)
    return pd.concat(out, ignore_index=True).sort_values(["repeat", "fold"], ignore_index=True)


def leave_one_site_out(spec_adhd, spec_sex, *, sample_weight: str = "2x", threshold: str = "nested",
                       data=None, cv_fn=None) -> pd.DataFrame:
    """Leave-one-site-out CV: the study site is used ONLY to form the folds.

    Each site in turn is the validation set and the other sites are the training set. Returns one row
    per held-out site (site, n_valid, class counts and the fold metrics). Small sites give very noisy
    F1 values; ``n_valid`` is reported so they can be read accordingly.
    """
    X, ya, ys, _ = data if data is not None else load_cv_data(spec_adhd, spec_sex,
                                                              extra_blocks=["meta_clean"])
    site = X[f"meta_clean__{SITE_COL}"]
    if site.isna().any():
        raise ValueError("study site has missing values")
    folds = pd.Series(site.astype(int).to_numpy(), index=X.index, name="fold")
    run = cv_fn or _spec_cv(spec_adhd, spec_sex, sample_weight=sample_weight, threshold=threshold)
    rows, _ = run(X, ya, ys, folds)
    df = _fold_frame(rows).rename(columns={"fold": "site"})
    cnt = pd.DataFrame({"site": folds.to_numpy(), "adhd": ya, "female": ys}).groupby("site").agg(
        n_adhd=("adhd", "sum"), n_female=("female", "sum"))
    return df.merge(cnt, left_on="site", right_index=True)


def learning_curve_project(spec_adhd, spec_sex, sizes: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0), *,
                           sample_weight: str = "2x", threshold: str = "nested", data=None,
                           seed: int = SEED, verbose: bool = False, cv_fn=None
                           ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Project score against training-set size on the shared 5 folds.

    For every outer fold the validation fold stays fixed and the training rows (the other 4 folds) are
    subsampled to a fraction in ``sizes``, stratified on the joint label (fraction 1.0 = the normal
    CV). Each call of ``cross_validate_specs`` gets a two-fold frame (fold 0 = the real validation
    fold, fold 1 = the subsample); the second fold only exists to satisfy the loop and is discarded.
    Returns (per-fold table, summary table with mean/SD per size).
    """
    X, ya, ys, folds = data if data is not None else load_cv_data(spec_adhd, spec_sex)
    group = joint_group(ya, ys)
    run = cv_fn or _spec_cv(spec_adhd, spec_sex, sample_weight=sample_weight, threshold=threshold)
    rows = []
    for k in sorted(folds.unique()):
        val = np.flatnonzero((folds == k).to_numpy())
        tr = np.flatnonzero((folds != k).to_numpy())
        for frac in sizes:
            sub = tr if frac >= 1.0 else train_test_split(tr, train_size=frac, stratify=group[tr],
                                                          random_state=seed)[0]
            keep = np.concatenate([val, sub])
            f2 = pd.Series(np.r_[np.zeros(len(val), int), np.ones(len(sub), int)], index=X.index[keep])
            fr, _ = run(X.iloc[keep], ya[keep], ys[keep], f2)
            m = fr[0]
            rows.append({"frac": float(frac), "fold": int(k), "n_train": len(sub), "n_valid": len(val),
                         **{c: m[c] for c in METRICS}})
        if verbose:
            print(f"  fold {k} done", flush=True)
    per = pd.DataFrame(rows)
    summ = per.groupby("frac").agg(n_train=("n_train", "mean"), score_mean=("score", "mean"),
                                   score_sd=("score", lambda s: s.std(ddof=1)),
                                   f1_adhd_mean=("f1_adhd", "mean"), f1_sex_mean=("f1_sex", "mean")
                                   ).reset_index()
    return per, summ


# --------------------------------------------------------------------------------------
# PP-A: drift table from the saved EDA results
# --------------------------------------------------------------------------------------
def drift_table(summary_path: str | Path = OUTPUT_DIR / "eda_summary.json") -> pd.DataFrame:
    """Train-dev vs test drift (KS, chi-square, adversarial AUC) from the saved EDA results.

    Long table: test, column, statistic, p_value, detail. The EDA ran on the train-dev children
    (no held-out, no labels) against the competition test inputs.
    """
    s = json.loads(Path(summary_path).read_text())
    parts = []
    parts.append(pd.DataFrame([{"test": "ks", "column": r["column"], "statistic": r["ks_stat"],
                                "p_value": r["p_value"],
                                "detail": f"median train {r['median_train']} vs test {r['median_test']}; "
                                          f"missing {r['missing_train']:.3f} vs {r['missing_test']:.3f}"}
                               for r in s["ks_drift"]]))
    parts.append(pd.DataFrame([{"test": "chi2", "column": r["column"], "statistic": r["cramers_v"],
                                "p_value": r["p_value"],
                                "detail": f"chi2 {r['chi2']}; levels only in test: {r['levels_only_in_test']}"}
                               for r in s["chi2_drift"]]))
    parts.append(pd.DataFrame([{"test": "adversarial_auc", "column": k, "statistic": v["mean"],
                                "p_value": np.nan,
                                "detail": f"fold AUCs {v['folds']}; top features: "
                                          f"{', '.join(s['adversarial_top20'].get(k, [])[:5])}"}
                               for k, v in s["adversarial_auc"].items()]))
    return pd.concat(parts, ignore_index=True)
