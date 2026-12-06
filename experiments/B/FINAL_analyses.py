"""Step 1 of B phase 2b: analyses on the FINAL out-of-fold predictions (no refits, train-dev children only).

  A4   results/B_final_subgroups.csv, results/B_final_subgroups_by_sex.csv
  E46  results/B_final_E46.csv            weighted ADHD F1 per age bin
  A12  results/B_final_A12.md + outputs/figures/B/final_A12_*.png   missed vs caught female-ADHD children
  Sex  results/B_final_sex_check.csv      predicted-female rate, per-fold sex thresholds, floor folds, accuracy

    python -m experiments.B.FINAL_analyses
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from experiments.B.E44_E46_analyses import scores  # noqa: E402
from src import features, report_adhd, results  # noqa: E402
from src.config import FIG_DIR, RESULTS_DIR  # noqa: E402
from src.features_meta import age_bin  # noqa: E402
from src.imbalance import THRESHOLD_GRID  # noqa: E402
from src.metrics import sample_weights  # noqa: E402

EXP = "FINAL"
SDQ = ["SDQ_SDQ_Hyperactivity", "SDQ_SDQ_Conduct_Problems", "SDQ_SDQ_Emotional_Problems", "SDQ_SDQ_Peer_Problems",
       "SDQ_SDQ_Prosocial", "SDQ_SDQ_Difficulties_Total", "SDQ_SDQ_Generating_Impact"]
AGE = "MRI_Track_Age_at_Scan"
SITE = ["Basic_Demos_Enroll_Year", "Basic_Demos_Study_Site", "MRI_Track_Scan_Location"]
ALL_FEMALE_ACC = 0.343


def subgroups():
    report_adhd.subgroup_table(EXP).to_csv(RESULTS_DIR / "B_final_subgroups.csv", index=False)
    report_adhd.sex_subgroup_table(EXP).to_csv(RESULTS_DIR / "B_final_subgroups_by_sex.csv", index=False)


def e46(oof, ya, ys):
    w = sample_weights(ya, ys)
    ages = features.load_features(["meta_clean"]).loc[oof.index, "meta_clean__" + AGE]
    bins = age_bin(ages).to_numpy()
    rows = []
    for b in ["<10", "10-13", ">13", "missing"]:
        m = bins == b
        rows.append({"row": EXP, "age_bin": b, "n": int(m.sum()), "n_adhd": int(ya[m].sum()),
                     "adhd_rate": float(ya[m].mean()), **scores(ya[m], oof["pred_adhd"].to_numpy()[m], w[m])})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "B_final_E46.csv", index=False)
    return pd.DataFrame(rows)


def a12(oof, ya, ys):
    M = features.load_features(["meta_clean"]).loc[oof.index]
    M.columns = [c.split("__", 1)[1] for c in M.columns]
    fem = (ya == 1) & (ys == 1)
    D = M[fem].copy()
    D["caught"] = oof["pred_adhd"].to_numpy()[fem] == 1
    D["n_missing"] = M[fem].isna().sum(1)
    n_c, n_m = int(D.caught.sum()), int((~D.caught).sum())
    rows = []
    for col in [AGE] + SDQ + ["n_missing"]:
        a, b = D.loc[D.caught, col].dropna(), D.loc[~D.caught, col].dropna()
        p = mannwhitneyu(a, b).pvalue if len(a) > 2 and len(b) > 2 else np.nan
        rows.append({"variable": col, "caught_mean": a.mean(), "caught_n": len(a), "missed_mean": b.mean(),
                     "missed_n": len(b), "diff_missed_minus_caught": b.mean() - a.mean(), "mannwhitney_p": p})
    T = pd.DataFrame(rows)
    miss = [{"variable": f"{c} missing (share)", "caught": D.loc[D.caught, c].isna().mean(),
             "missed": D.loc[~D.caught, c].isna().mean()} for c in [AGE, "Barratt_Barratt_P2_Edu", "SDQ_SDQ_Hyperactivity"]]
    site = {c: pd.crosstab(D[c].astype("Int64"), D.caught.map({True: "caught", False: "missed"})) for c in SITE}
    cols = [AGE, "SDQ_SDQ_Hyperactivity", "SDQ_SDQ_Conduct_Problems", "SDQ_SDQ_Emotional_Problems",
            "SDQ_SDQ_Peer_Problems", "SDQ_SDQ_Prosocial", "SDQ_SDQ_Generating_Impact", "n_missing"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for ax, col in zip(axes.ravel(), cols):
        ax.boxplot([D.loc[D.caught, col].dropna(), D.loc[~D.caught, col].dropna()],
                   tick_labels=[f"caught\n(n={n_c})", f"missed\n(n={n_m})"])
        ax.set_title(col.replace("SDQ_SDQ_", "SDQ ").replace("MRI_Track_", ""), fontsize=9)
    fig.suptitle("Female-ADHD children: caught vs missed by FINAL (out-of-fold)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "B" / "final_A12_missed_vs_caught.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, c in zip(axes, SITE):
        site[c].plot.bar(ax=ax, stacked=True, color=["#4C78A8", "#E45756"], legend=ax is axes[0])
        ax.set_title(c.replace("Basic_Demos_", "").replace("MRI_Track_", ""), fontsize=9)
        ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "B" / "final_A12_site_counts.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    md = ["# A12 on FINAL: missed vs caught female-ADHD children", "",
          f"Row analysed: `{EXP}` (out-of-fold predictions, 5 folds, train-dev children only).",
          f"Female-ADHD children: {n_c + n_m}; caught (predicted ADHD): {n_c}; missed: {n_m}.", "",
          f"Means (Mann-Whitney p-values are exploratory and uncorrected and rest on {n_m} missed children, so "
          "differences are descriptive):", "", T.round(3).to_markdown(index=False), "", "Missingness:", "",
          pd.DataFrame(miss).round(3).to_markdown(index=False), "", "Site / period counts:", ""]
    for c, t in site.items():
        md += [f"`{c}`", "", t.to_markdown(), ""]
    md += ["Figures: `outputs/figures/B/final_A12_missed_vs_caught.png`, `outputs/figures/B/final_A12_site_counts.png`.", ""]
    (RESULTS_DIR / "B_final_A12.md").write_text("\n".join(md), encoding="utf-8")
    return T, n_c, n_m


def sex_check(oof, ys):
    r = results.load_rows([EXP])[0]
    rows = []
    for f in r["folds"]:
        k = f["fold"]
        m = oof["fold"].to_numpy() == k
        rows.append({"scope": f"fold {k}", "t_sex": f["t_sex"], "at_floor": f["t_sex"] <= THRESHOLD_GRID[0] + 1e-9,
                     "pred_female_rate": float(oof["pred_sex"].to_numpy()[m].mean()), "sex_f1": f["f1_sex"],
                     "sex_acc": f["acc_sex"], "sex_acc_minus_allfemale": f["acc_sex"] - ALL_FEMALE_ACC})
    folds = pd.DataFrame(rows)
    acc = float((oof["pred_sex"].to_numpy() == ys).mean())
    summ = {"scope": "pooled", "t_sex": folds["t_sex"].mean(), "at_floor": f"{int(folds['at_floor'].sum())} of {len(folds)}",
            "pred_female_rate": float(oof["pred_sex"].mean()), "sex_f1": r["mean"]["f1_sex"], "sex_acc": acc,
            "sex_acc_minus_allfemale": acc - ALL_FEMALE_ACC}
    out = pd.concat([pd.DataFrame([summ]), folds], ignore_index=True)
    out["true_female_rate"] = float(ys.mean())
    out.to_csv(RESULTS_DIR / "B_final_sex_check.csv", index=False)
    return out


def main():
    oof = results.load_oof(EXP)
    ya, ys = features.get_labels(oof.index)
    ya, ys = ya.loc[oof.index].to_numpy(), ys.loc[oof.index].to_numpy()
    subgroups()
    print(pd.read_csv(RESULTS_DIR / "B_final_subgroups.csv").round(3).to_string(index=False))
    print(pd.read_csv(RESULTS_DIR / "B_final_subgroups_by_sex.csv").round(3).to_string(index=False))
    print(e46(oof, ya, ys).round(3).to_string(index=False))
    T, n_c, n_m = a12(oof, ya, ys)
    print(f"A12: caught {n_c}, missed {n_m}")
    print(T.round(3).to_string(index=False))
    print(sex_check(oof, ys).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
