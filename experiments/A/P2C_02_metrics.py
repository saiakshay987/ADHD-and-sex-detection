"""Phase 2c, step 2: every held-out number, computed from the SAVED predictions file only.

    python -m experiments.A.P2C_02_metrics [--pred FILE --out DIR --lock FILE]   (defaults: the real files)

Reads outputs/heldout_predictions.csv (the labels are in it; no feature or label is loaded again), and writes
results/A_table2.md, results/A_table2.csv, results/A_heldout_subgroups.csv, results/A_heldout_metrics.json,
outputs/figures/A/heldout_confusion_{adhd,sex}.png and outputs/figures/A/heldout_subgroups.png.
It appends the final score to the lock file. The thresholds are not used here: the saved hard predictions are scored.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from experiments.A import final_tools as ft

MIN_N = 15


def sub_row(kind, label, d):
    ya, ys, pa, ps = (d[c].to_numpy(dtype=int) for c in ("y_adhd", "y_sex", "pred_adhd", "pred_sex"))
    from src.metrics import score_components
    sc = score_components(ya, ys, pa, ps)
    return {"kind": kind, "group": label, "n": len(d), "n_adhd": int(ya.sum()), "n_female": int(ys.sum()),
            "few_children_lt15": bool(len(d) < MIN_N),
            "adhd_recall": float(recall_score(ya, pa, zero_division=0)) if ya.sum() else np.nan,
            "adhd_precision": float(precision_score(ya, pa, zero_division=0)) if pa.sum() else np.nan,
            "pred_adhd_rate": float(pa.mean()), "adhd_accuracy": float(accuracy_score(ya, pa)),
            "sex_recall": float(recall_score(ys, ps, zero_division=0)) if ys.sum() else np.nan,
            "pred_female_rate": float(ps.mean()), "sex_accuracy": float(accuracy_score(ys, ps)),
            # F1 is only reported where the true label of that target has both classes inside the group
            "f1_adhd": sc["f1_adhd"] if 0 < ya.sum() < len(ya) else np.nan,
            "f1_sex": sc["f1_sex"] if 0 < ys.sum() < len(ys) else np.nan,
            "score": sc["score"] if (0 < ya.sum() < len(ya) and 0 < ys.sum() < len(ys)) else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred")
    ap.add_argument("--out")
    ap.add_argument("--lock")
    a = ap.parse_args()
    ft.setup()
    from src import results
    from src.analysis import bootstrap_ci
    from src.config import FIG_DIR, OUTPUT_DIR, RESULTS_DIR
    from src.metrics import score_components
    from src.report_adhd import plot_confusion
    real = a.pred is None
    pred_path = Path(a.pred) if a.pred else OUTPUT_DIR / "heldout_predictions.csv"
    res_dir = Path(a.out) if a.out else RESULTS_DIR
    fig_dir = Path(a.out) / "figures" if a.out else FIG_DIR / "A"
    lock_path = Path(a.lock) if a.lock else RESULTS_DIR / "HOLDOUT_LOCK.txt"
    df = pd.read_csv(pred_path)
    ya, ys, pa, ps = (df[c].to_numpy(dtype=int) for c in ("y_adhd", "y_sex", "pred_adhd", "pred_sex"))
    cfg = json.loads((RESULTS_DIR / "FINAL_CONFIG.json").read_text())["thresholds"]
    assert ((df["p_adhd"] >= cfg["fit_final_t_adhd"]).astype(int) == pa).all(), "ADHD predictions do not match the frozen threshold"
    assert ((df["p_sex"] >= cfg["fit_final_t_sex"]).astype(int) == ps).all(), "Sex predictions do not match the frozen threshold"

    model = score_components(ya, ys, pa, ps)
    base = score_components(ya, ys, np.ones_like(ya), np.ones_like(ys))
    ci = bootstrap_ci(ya, ys, pa, ps, n=1000, seed=42)
    cv = results.load_rows(["FINAL"])[0]
    allpos = results.load_rows(["E02-allpos"])[0]
    m = {"n": len(df), "heldout": model, "heldout_all_positive": base,
         "bootstrap": {"n_boot": ci["n_boot"], "seed": 42, "score": ci["score"], "female_adhd_recall": ci["female_adhd_recall"]},
         "cv_final": {"mean": cv["mean"], "sd": cv["sd"]}, "cv_all_positive": {"mean": allpos["mean"], "sd": allpos["sd"]},
         "n_adhd": int(ya.sum()), "n_female": int(ys.sum()), "n_female_adhd": int(((ya == 1) & (ys == 1)).sum())}
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "A_heldout_metrics.json").write_text(json.dumps(m, indent=1))

    # Table 2
    rows = [
        {"row": "FINAL, held-out (243 children, scored once)", "project_score": model["score"],
         "ci95_lo": ci["score"]["lo"], "ci95_hi": ci["score"]["hi"], "f1_adhd": model["f1_adhd"], "f1_sex": model["f1_sex"], "n": len(df)},
        {"row": "FINAL, cross-validated (970 train-dev children, 5 folds, mean ± SD)", "project_score": cv["mean"]["score"],
         "ci95_lo": np.nan, "ci95_hi": np.nan, "f1_adhd": cv["mean"]["f1_adhd"], "f1_sex": cv["mean"]["f1_sex"], "n": 970,
         "sd_project_score": cv["sd"]["score"], "sd_f1_adhd": cv["sd"]["f1_adhd"], "sd_f1_sex": cv["sd"]["f1_sex"]},
        {"row": "All-positive baseline, held-out (every child ADHD and female)", "project_score": base["score"],
         "ci95_lo": np.nan, "ci95_hi": np.nan, "f1_adhd": base["f1_adhd"], "f1_sex": base["f1_sex"], "n": len(df)},
        {"row": "All-positive baseline, cross-validated (E02-allpos)", "project_score": allpos["mean"]["score"],
         "ci95_lo": np.nan, "ci95_hi": np.nan, "f1_adhd": allpos["mean"]["f1_adhd"], "f1_sex": allpos["mean"]["f1_sex"], "n": 970,
         "sd_project_score": allpos["sd"]["score"], "sd_f1_adhd": allpos["sd"]["f1_adhd"], "sd_f1_sex": allpos["sd"]["f1_sex"]}]
    t2 = pd.DataFrame(rows)
    t2.to_csv(res_dir / "A_table2.csv", index=False)
    md = ["# Table 2: held-out score of the frozen final model", "",
          f"Single scoring of the {len(df)} held-out children with the model fitted on the 970 train-dev children "
          "(`results/FINAL_CONFIG.json`; thresholds ADHD 0.50, Sex 0.22). Project score = mean of the positive-class F1 for ADHD and "
          "Sex_F, female-ADHD children weigh 2. CI = 95% percentile bootstrap of the children (1000 resamples, seed 42).", "",
          "| Row | Project score | 95% CI | ADHD F1 | Sex F1 | n |", "|---|---|---|---|---|---|",
          f"| FINAL, held-out | **{model['score']:.3f}** | [{ci['score']['lo']:.3f}, {ci['score']['hi']:.3f}] | {model['f1_adhd']:.3f} | {model['f1_sex']:.3f} | {len(df)} |",
          f"| FINAL, cross-validated (5 folds, mean ± SD) | {cv['mean']['score']:.3f} ± {cv['sd']['score']:.3f} | | "
          f"{cv['mean']['f1_adhd']:.3f} ± {cv['sd']['f1_adhd']:.3f} | {cv['mean']['f1_sex']:.3f} ± {cv['sd']['f1_sex']:.3f} | 970 |",
          f"| All-positive baseline, held-out | {base['score']:.3f} | | {base['f1_adhd']:.3f} | {base['f1_sex']:.3f} | {len(df)} |",
          f"| All-positive baseline, cross-validated (E02-allpos) | {allpos['mean']['score']:.3f} ± {allpos['sd']['score']:.3f} | | "
          f"{allpos['mean']['f1_adhd']:.3f} ± {allpos['sd']['f1_adhd']:.3f} | {allpos['mean']['f1_sex']:.3f} ± {allpos['sd']['f1_sex']:.3f} | 970 |", "",
          f"Held-out composition: {m['n_adhd']} ADHD, {m['n_female']} female, {m['n_female_adhd']} female-ADHD children.",
          f"Bootstrap CI of the female-ADHD recall: {ci['female_adhd_recall']['estimate']:.3f} "
          f"[{ci['female_adhd_recall']['lo']:.3f}, {ci['female_adhd_recall']['hi']:.3f}].", ""]
    (res_dir / "A_table2.md").write_text("\n".join(md))

    # confusion matrices
    cm_a = plot_confusion(ya, pa, "ADHD_Outcome, held-out (243 children)", fig_dir / "heldout_confusion_adhd.png", ("no ADHD", "ADHD"))
    cm_s = plot_confusion(ys, ps, "Sex_F, held-out (243 children)", fig_dir / "heldout_confusion_sex.png", ("male", "female"))
    m["confusion_adhd"], m["confusion_sex"] = cm_a.tolist(), cm_s.tolist()
    (res_dir / "A_heldout_metrics.json").write_text(json.dumps(m, indent=1))

    # subgroups: sex x ADHD, then study site
    sub = []
    for name, mask in (("female-ADHD", (ya == 1) & (ys == 1)), ("male-ADHD", (ya == 1) & (ys == 0)),
                       ("female-control", (ya == 0) & (ys == 1)), ("male-control", (ya == 0) & (ys == 0)),
                       ("all girls", ys == 1), ("all boys", ys == 0)):
        sub.append(sub_row("sex x ADHD", name, df[mask]))
    if df["study_site"].notna().any():
        for s, d in df.groupby("study_site"):
            sub.append(sub_row("study site", f"site {int(s)}", d))
    st = pd.DataFrame(sub)
    st.to_csv(res_dir / "A_heldout_subgroups.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = st[["kind", "group", "n", "few_children_lt15", "adhd_recall", "pred_adhd_rate", "sex_recall", "pred_female_rate", "f1_adhd", "f1_sex", "score"]].copy()
    show["few_children_lt15"] = show["few_children_lt15"].map({True: "yes", False: ""})
    show = show.rename(columns={"few_children_lt15": "n<15", "adhd_recall": "ADHD recall", "pred_adhd_rate": "pred. ADHD",
                                "sex_recall": "Sex recall", "pred_female_rate": "pred. female", "f1_adhd": "ADHD F1",
                                "f1_sex": "Sex F1", "score": "score"})
    cell = show.map(lambda v: ("-" if np.isnan(v) else f"{v:.2f}") if isinstance(v, float) else str(v))
    fig, ax = plt.subplots(figsize=(12, 0.45 * len(show) + 1.2))
    ax.axis("off")
    tb = ax.table(cellText=cell.values, colLabels=list(cell.columns), loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.auto_set_column_width(list(range(len(cell.columns))))
    tb.scale(1, 1.3)
    ax.set_title("Held-out subgroups (hard predictions at the frozen thresholds; groups with fewer than 15 children flagged)", fontsize=9)
    fig.savefig(fig_dir / "heldout_subgroups.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(t2.round(4).to_string(index=False))
    print(json.dumps({"ci": ci["score"]}, indent=1))
    print("confusion ADHD", cm_a.tolist(), "Sex", cm_s.tolist())
    print(st.round(3).to_string(index=False))
    if lock_path.exists():
        txt = lock_path.read_text().replace("final_project_score: pending",
                                            f"final_project_score: {model['score']:.4f} (ADHD F1 {model['f1_adhd']:.4f}, Sex F1 {model['f1_sex']:.4f}; "
                                            f"95% CI [{ci['score']['lo']:.4f}, {ci['score']['hi']:.4f}]; all-positive baseline {base['score']:.4f})")
        lock_path.write_text(txt)


if __name__ == "__main__":
    main()
