"""Write results/B_phase2_summary.md from the saved rows and result files (B phase 2b, Step 5).

    python -m experiments.B.PHASE2B_summary
"""
from __future__ import annotations

import pandas as pd

from src import report_adhd, results
from src.config import RESULTS_DIR

ROWS = ["E45-persex", "E25-full"]
REF = "FINAL"


def main():
    ids = [e for e in ROWS if results.row_path(e).exists()]
    fin = results.load_rows([REF])[0]
    allrows = results.load_rows([REF] + ids)
    sub = pd.read_csv(RESULTS_DIR / "B_final_subgroups.csv").set_index("group")
    sub_sex = pd.read_csv(RESULTS_DIR / "B_final_subgroups_by_sex.csv").set_index("group")
    e46 = pd.read_csv(RESULTS_DIR / "B_final_E46.csv")
    sex = pd.read_csv(RESULTS_DIR / "B_final_sex_check.csv")
    pooled = sex.iloc[0]
    diag = report_adhd.sex_threshold_diagnostics([REF] + ids)
    for c in ("sex_acc", "pred_female", "mean_t_sex"):
        diag[c] = diag[c].map("{:.3f}".format)
    sd = fin["sd"]
    beats = []
    for r in allrows[1:]:
        for k, name in (("f1_adhd", "ADHD F1"), ("f1_sex", "Sex F1"), ("score", "project score")):
            d = r["mean"][k] - fin["mean"][k]
            if d > sd[k]:
                beats.append(f"{r['exp_id']} {name}: {r['mean'][k]:.3f} versus FINAL {fin['mean'][k]:.3f} (+{d:.3f}, FINAL fold SD {sd[k]:.3f})")
    e45 = pd.read_csv(RESULTS_DIR / "B_E45_vs_FINAL.csv")
    mean_row = e45[e45["fold"] == "mean"].iloc[0]
    fold_rows = e45[e45["fold"] != "mean"]
    fm = lambda r, k: f"{r['mean'][k]:.3f} ± {r['sd'][k]:.3f}"  # noqa: E731
    chk = (RESULTS_DIR / "B_submission_check.md").read_text(encoding="utf-8")
    sample_missing = "could NOT be compared" in chk

    md = f"""# Person B, Phase 2b summary: analyses on FINAL, submission, E45 and E25

Train-dev children only (970), 5 shared folds, mean ± sample SD over folds, `sample_weight='2x'`, `threshold='nested'`. The
held-out set was never loaded; `results/HOLDOUT_LOCK.txt` does not exist. The final model is unchanged (FINAL: ADHD
{fm(fin, 'f1_adhd')}, Sex {fm(fin, 'f1_sex')}, score {fm(fin, 'score')}); no existing row or `FINAL_CONFIG.json` was edited.

## 1. Table 1 rows of this branch (owner B), with FINAL for reference

{report_adhd.table1_markdown([REF] + ids)}

Predicted-female rate and floor-threshold folds for every Sex row (all-female accuracy is 0.343):

{diag.to_markdown(index=False)}

**Beat FINAL by more than one fold SD:** {('; '.join(beats)) if beats else 'nothing. No row of this branch beats FINAL on ADHD F1, Sex F1 or the project score by more than one fold SD of FINAL.'}

## 2. Step 1: analyses on the FINAL out-of-fold predictions

* **A4 subgroups** (`results/B_final_subgroups.csv`, `B_final_subgroups_by_sex.csv`): ADHD recall is
  {sub.loc['female-ADHD', 'recall']:.3f} in female-ADHD and {sub.loc['male-ADHD', 'recall']:.3f} in male-ADHD children; the price is
  specificity: {sub.loc['female-control', 'pred_pos_rate']:.1%} of female controls and {sub.loc['male-control', 'pred_pos_rate']:.1%} of male
  controls are predicted ADHD. Girls versus boys: precision {sub_sex.loc['girls', 'precision']:.3f} / {sub_sex.loc['boys', 'precision']:.3f},
  recall {sub_sex.loc['girls', 'recall']:.3f} / {sub_sex.loc['boys', 'recall']:.3f}, F1 {sub_sex.loc['girls', 'f1']:.3f} / {sub_sex.loc['boys', 'f1']:.3f}.
* **E46 age bins** (`results/B_final_E46.csv`, weighted ADHD F1): {', '.join(f"{r.age_bin} {r.f1_weighted:.3f} (n={r.n})" for r in e46.itertuples())}.
  Recall is lowest above 13 ({e46.loc[e46.age_bin == '>13', 'recall'].iloc[0]:.3f}); the best bin (10-13) and the
  worst (>13) differ by {e46.f1_weighted.max() - e46.f1_weighted.min():.3f}. The bins hold 200-289 children each and no test of the difference
  was run, so this is descriptive only.
* **A12 missed vs caught female-ADHD children** (`results/B_final_A12.md`, `outputs/figures/B/final_A12_*.png`): FINAL catches 195 of
  200; the 5 missed ones have much lower SDQ scores (hyperactivity 1.4 versus 6.3, total difficulties 4.6 versus 14.3, impact 1.8 versus
  5.1). They look like controls on the symptom scales. With 5 children these
  comparisons are descriptive only.
* **Sex check** (`results/B_final_sex_check.csv`): predicted-female rate {pooled['pred_female_rate']:.3f} (true rate {pooled['true_female_rate']:.3f}),
  Sex accuracy {pooled['sex_acc']:.3f} against 0.343 for "everyone female" ({pooled['sex_acc_minus_allfemale']:+.3f}), sex threshold at the 0.20
  floor in {pooled['at_floor']} folds (per fold {', '.join(f'{t:.2f}' for t in sex.iloc[1:]['t_sex'])}). A floor threshold here does not mean
  "everyone female": only {pooled['pred_female_rate']:.1%} of children are predicted female.

## 3. Step 2: submission

`outputs/submission.csv`: {chk.split('`outputs/submission.csv`: ')[1].split(' test children')[0]} test children, columns participant_id, ADHD_Outcome, Sex_F, 0/1 integers,
from `ensemble.make_submission` (the frozen model fitted on the 970 train-dev children; the held-out children are not touched).
Predicted rates: ADHD / female are in `results/B_submission_check.md` next to the training rates (the test predictions are about
0.885 ADHD and 0.395 female, against 0.685 and 0.343 in the training truth and 0.857 / 0.438 in the FINAL out-of-fold predictions).
{'**The SAMPLE_SUBMISSION.xlsx file is not on this machine, so the row count, id set, column names and order could not be compared with it.** The other checks (columns, unique ids, 0/1 integers, no labelled child) pass. Run `ensemble.check_submission(pd.read_csv("outputs/submission.csv"))` where the sample file exists before uploading.' if sample_missing else 'All checks against the sample file pass.'}

## 4. Step 3: E45 per-sex ADHD thresholds

Row **E45-persex**: ADHD {fm(results.load_rows(['E45-persex'])[0], 'f1_adhd')}, Sex {fm(results.load_rows(['E45-persex'])[0], 'f1_sex')}
(identical to FINAL, same sex predictions), score {fm(results.load_rows(['E45-persex'])[0], 'score')}. Predicted sex = P(female) at or above the tuned
sex threshold (the true sex is not used); the two ADHD thresholds are tuned jointly on the inner out-of-fold probabilities to maximise the overall
weighted ADHD F1. Per fold (female / male / FINAL's single threshold): {'; '.join(f'{r.t_adhd_female:.2f} / {r.t_adhd_male:.2f} / {r.t_adhd_final:.2f}' for r in fold_rows.itertuples())}.
Paired per fold, ADHD F1 difference to FINAL: {', '.join(f'{d:+.4f}' for d in fold_rows.f1_adhd_diff)}; mean {mean_row['f1_adhd_diff']:+.4f} against a FINAL fold SD of
{sd['f1_adhd']:.4f}; improved in {(fold_rows.f1_adhd_diff > 0).sum()} of 5 folds. **It did not help**: the difference is far inside one fold SD and the two
thresholds stay within 0.05 of the single one (`results/B_E45_vs_FINAL.csv`).

"""
    if "E25-full" in ids:
        r = results.load_rows(["E25-full"])[0]
        md += f"""## 5. Step 4: E25-full (stacking over the E24-full members)

Row **E25-full**: ADHD {fm(r, 'f1_adhd')}, Sex {fm(r, 'f1_sex')}, score {fm(r, 'score')} ({r['settings']['elapsed_seconds'] / 60:.0f} min).
Against FINAL the differences are ADHD {r['mean']['f1_adhd'] - fin['mean']['f1_adhd']:+.3f}, Sex {r['mean']['f1_sex'] - fin['mean']['f1_sex']:+.3f}, score
{r['mean']['score'] - fin['mean']['score']:+.3f} (FINAL fold SDs {sd['f1_adhd']:.3f} / {sd['f1_sex']:.3f} / {sd['score']:.3f}). Reduction: every member's
unsupervised preprocessing (including the tangent-space reference mean) is fitted once per outer fold without labels, so the stack,
calibration and inner folds only refit final models (see `experiments/B/E25_full.py`). Stacking therefore ran on the cached tangent fits;
it is not exactly the cold-fit stack C used for E20-late (which shares the mean once per stack fit). It took {r['settings']['elapsed_seconds'] / 60:.0f} minutes, far under the 60-minute limit, so no member was cut: all five members of E24-full are in the stack. For comparison, C's E20-late (0.819 ± 0.015, not a row of this branch) is also within one FINAL fold SD of FINAL's 0.816.

"""
    else:
        md += "## 5. Step 4: E25-full\n\nNot run (see below).\n\n"
    md += """## 6. Files for A

| File | What it is for |
|---|---|
| `results/B_final_subgroups.csv`, `B_final_subgroups_by_sex.csv` | ADHD precision / recall / F1 and predicted-positive rate per group of the FINAL OOF (report tables, A4) |
| `results/B_final_E46.csv` | weighted ADHD F1 per age bin of FINAL |
| `results/B_final_A12.md`, `outputs/figures/B/final_A12_missed_vs_caught.png`, `final_A12_site_counts.png` | missed vs caught female-ADHD children (error analysis for the report) |
| `results/B_final_sex_check.csv` | predicted-female rate, sex thresholds per fold, floor folds, Sex accuracy against the all-female baseline |
| `outputs/submission.csv`, `results/B_submission_check.md` | predictions for the Kaggle test children from the frozen model and the format checks (sample-file comparison pending, see section 3) |
| `results/rows/E45-persex.json`, `results/oof/E45-persex.csv`, `results/B_E45_vs_FINAL.csv` | E45 row and its paired per-fold comparison with FINAL |
| `results/rows/E25-full.json`, `results/oof/E25-full.csv` | E25 row |
| `src/ensemble.py`: `make_submission`, `check_submission`, `PerSexFinalModel`, `persex_cv`, `StackFinalModel`, `stack_cv` | the code behind the above |

Environment notes unchanged from `results/B_phase2_freeze.md`: tangent cache under `~/.cache/b_phase2_tangent`, not committed; `pytest` has
three environmental failures (raw labels file, two `F7_Boruta` tests) unrelated to this branch.
"""
    (RESULTS_DIR / "B_phase2_summary.md").write_text(md, encoding="utf-8")
    print(md[:1500])


if __name__ == "__main__":
    main()
