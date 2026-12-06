"""Builds results/A_E21.md from the saved E21 rows (tables are computed; the reading is in READING_FILE).

    python -m experiments.A.E21_report
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src import results
from src.config import RESULTS_DIR

ROW_IDS = ["E21-meta", "E21-conn", "E21-early", "E21-late"]
REF = "E02-allpos"
FLOOR = 0.20
READING_FILE = Path(__file__).with_name("E21_reading.md")


def pm(r, k):
    return f"{r['mean'][k]:.3f} ± {r['sd'][k]:.3f}"


def stats_for(r):
    folds = r["folds"]
    oof = results.load_oof(r["exp_id"])
    return {
        "t_sex_mean": float(np.mean([f["t_sex"] for f in folds])),
        "t_sex_floor": int(sum(f["t_sex"] <= FLOOR + 1e-9 for f in folds)),
        "t_adhd_mean": float(np.mean([f["t_adhd"] for f in folds])),
        "t_adhd_floor": int(sum(f["t_adhd"] <= FLOOR + 1e-9 for f in folds)),
        "female_rate": float(oof["pred_sex"].mean()),
        "adhd_rate": float(oof["pred_adhd"].mean()),
    }


def main():
    ref = results.load_rows([REF])[0]
    allf_acc, allp_score = ref["mean"]["acc_sex"], ref["mean"]["score"]
    rows = [r for r in results.load_rows([i for i in ROW_IDS if results.row_path(i).exists()])]
    absent = [i for i in ROW_IDS if not results.row_path(i).exists()]
    st = {r["exp_id"]: stats_for(r) for r in rows}

    L = ["# E21: modality ablation (Person A)", "",
         "Both targets, `sample_weight='2x'`, `threshold='nested'`, `focus='both'`, 970 train-dev children, the 5 shared "
         "folds, mean ± SD over folds. The held-out set was never loaded. Reference: E02-allpos (every child "
         f"predicted ADHD and female) scores {pm(ref, 'score')} (ADHD F1 {pm(ref, 'f1_adhd')}, Sex F1 {pm(ref, 'f1_sex')}), "
         f"with Sex accuracy {allf_acc:.3f}.", "",
         "## Specs", "",
         "| Row | ADHD model | Sex model |", "|---|---|---|"]
    for r in rows:
        L.append(f"| {r['exp_id']} | {r['specs']['adhd']['name']} | {r['specs']['sex']['name']} |")
    L += ["", "## Scores", "",
          "| Row | ADHD F1 | Sex F1 | Project score | Gain over 0.738 (E02-allpos) |", "|---|---|---|---|---|"]
    for r in [ref] + rows:
        g = r["mean"]["score"] - allp_score
        L.append(f"| {r['exp_id']} | {pm(r, 'f1_adhd')} | {pm(r, 'f1_sex')} | {pm(r, 'score')} | "
                 f"{'0 (reference)' if r is ref else f'{g:+.3f}'} |")
    L += ["", "## Is the Sex F1 real or 'everyone female'?", "",
          f"Nested Sex threshold grid floor = {FLOOR:.2f} (threshold at the floor means every child is predicted female). "
          f"All-female Sex accuracy = {allf_acc:.3f}. Sex F1 gain is over the all-female Sex F1 "
          f"{ref['mean']['f1_sex']:.3f}; ADHD F1 gain is over the all-ADHD F1 {ref['mean']['f1_adhd']:.3f}.", "",
          "| Row | Mean nested Sex threshold | Folds with Sex threshold = 0.20 (of 5) | Predicted female (OOF) | "
          "Sex accuracy | Sex accuracy minus 0.343 | Sex F1 gain over all-female | Mean nested ADHD threshold | "
          "Folds with ADHD threshold = 0.20 | Predicted ADHD (OOF) | ADHD accuracy | ADHD F1 gain over all-ADHD |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s, m = st[r["exp_id"]], r["mean"]
        L.append(f"| {r['exp_id']} | {s['t_sex_mean']:.3f} | {s['t_sex_floor']} | {s['female_rate']:.3f} | "
                 f"{m['acc_sex']:.3f} | {m['acc_sex'] - allf_acc:+.3f} | {m['f1_sex'] - ref['mean']['f1_sex']:+.3f} | "
                 f"{s['t_adhd_mean']:.3f} | {s['t_adhd_floor']} | {s['adhd_rate']:.3f} | {m['acc_adhd']:.3f} | "
                 f"{m['f1_adhd'] - ref['mean']['f1_adhd']:+.3f} |")
    L += ["", "## Not run", ""]
    if "E21-late" in absent:
        L.append("- **E21-late**: skipped, `models_sex.late_fusion_spec` does not exist in `src/models_sex.py`.")
    for i in absent:
        if i != "E21-late":
            L.append(f"- **{i}**: no row saved.")
    L += ["- **E21-early, ADHD side**: neither `results/C_phase1_summary.md` nor `results/C_phase2_summary.md` names a "
          "`conn_spec(..., with_meta=True)` for ADHD (the phase 2 summary does not exist yet), so the ADHD model is "
          "`best_adhd_spec()`, identical to E21-meta. E21-early therefore differs from E21-meta only on the Sex side."]
    L += ["", "## Reading", "", READING_FILE.read_text().strip() if READING_FILE.exists() else "(pending)", ""]
    (RESULTS_DIR / "A_E21.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
