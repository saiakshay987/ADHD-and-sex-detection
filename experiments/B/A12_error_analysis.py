"""A12 error analysis: missed versus caught female-ADHD children (OOF predictions of the best single-family row)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from experiments.B.common import load_choices
from src import features, results
from src.config import FIG_DIR, RESULTS_DIR

SDQ = ["SDQ_SDQ_Hyperactivity", "SDQ_SDQ_Conduct_Problems", "SDQ_SDQ_Emotional_Problems", "SDQ_SDQ_Peer_Problems",
       "SDQ_SDQ_Prosocial", "SDQ_SDQ_Difficulties_Total", "SDQ_SDQ_Generating_Impact"]
AGE = "MRI_Track_Age_at_Scan"
SITE = ["Basic_Demos_Enroll_Year", "Basic_Demos_Study_Site", "MRI_Track_Scan_Location"]

if __name__ == "__main__":
    best = load_choices()["best_family_row"]
    oof = results.load_oof(best)
    ya, ys = features.get_labels(oof.index)
    M = features.load_features(["meta_clean"]).loc[oof.index]
    M.columns = [c.split("__", 1)[1] for c in M.columns]
    fem = ((ya.loc[oof.index] == 1) & (ys.loc[oof.index] == 1)).to_numpy()
    D = M[fem].copy()
    D["caught"] = oof.loc[M.index[fem], "pred_adhd"].to_numpy() == 1
    D["n_missing"] = M[fem].isna().sum(1)
    n_c, n_m = int(D.caught.sum()), int((~D.caught).sum())
    rows = []
    for col in [AGE] + SDQ + ["n_missing"]:
        a, b = D.loc[D.caught, col].dropna(), D.loc[~D.caught, col].dropna()
        p = mannwhitneyu(a, b).pvalue if len(a) > 2 and len(b) > 2 else np.nan
        rows.append({"variable": col, "caught_mean": a.mean(), "caught_n": len(a), "missed_mean": b.mean(), "missed_n": len(b),
                     "diff_missed_minus_caught": b.mean() - a.mean(), "mannwhitney_p": p})
    T = pd.DataFrame(rows)
    miss_rows = [{"variable": f"{c} missing (share)", "caught": D.loc[D.caught, c].isna().mean(), "missed": D.loc[~D.caught, c].isna().mean()}
                 for c in [AGE, "Barratt_Barratt_P2_Edu", "SDQ_SDQ_Hyperactivity"]]
    site_tabs = {c: pd.crosstab(D[c].astype("Int64"), D.caught.map({True: "caught", False: "missed"})) for c in SITE}
    # figures
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for ax, col in zip(axes.ravel(), [AGE, "SDQ_SDQ_Hyperactivity", "SDQ_SDQ_Conduct_Problems", "SDQ_SDQ_Emotional_Problems",
                                      "SDQ_SDQ_Peer_Problems", "SDQ_SDQ_Prosocial", "SDQ_SDQ_Generating_Impact", "n_missing"]):
        ax.boxplot([D.loc[D.caught, col].dropna(), D.loc[~D.caught, col].dropna()], tick_labels=[f"caught\n(n={n_c})", f"missed\n(n={n_m})"])
        ax.set_title(col.replace("SDQ_SDQ_", "SDQ ").replace("MRI_Track_", ""), fontsize=9)
    fig.suptitle(f"Female-ADHD children: caught vs missed by {best} (out-of-fold)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "B" / "A12_missed_vs_caught.png", dpi=150, bbox_inches="tight")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, c in zip(axes, SITE):
        site_tabs[c].plot.bar(ax=ax, stacked=True, color=["#4C78A8", "#E45756"], legend=ax is axes[0])
        ax.set_title(c.replace("Basic_Demos_", "").replace("MRI_Track_", ""), fontsize=9); ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "B" / "A12_site_counts.png", dpi=150, bbox_inches="tight")
    # report
    md = [f"# A12 error analysis: missed vs caught female-ADHD children", "",
          f"Row analysed: `{best}` (best single-family row so far by ADHD F1), out-of-fold predictions of all 5 folds.",
          f"Female-ADHD children: {n_c + n_m}; caught (predicted ADHD): {n_c}; missed: {n_m}.", "",
          "Means (Mann-Whitney U p-values are exploratory, uncorrected, and rest on only "
          f"{n_m} missed children, so differences are descriptive):", "", T.round(3).to_markdown(index=False), "",
          "Missingness:", "", pd.DataFrame(miss_rows).round(3).to_markdown(index=False), "", "Site / period counts:", ""]
    for c, t in site_tabs.items():
        md += [f"`{c}`", "", t.to_markdown(), ""]
    md += ["Figures: `outputs/figures/B/A12_missed_vs_caught.png`, `outputs/figures/B/A12_site_counts.png`.", ""]
    (RESULTS_DIR / "B_A12_errors.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:14]))
