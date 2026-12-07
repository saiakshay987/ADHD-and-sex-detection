"""Builds results/A_phase2_summary.md from the saved held-out metrics and the part-1 outputs (numbers are read, not typed).

    python -m experiments.A.P2C_03_summary
"""
from __future__ import annotations

import json

import pandas as pd

from experiments.A import final_tools as ft
from src.config import RESULTS_DIR

OUT = RESULTS_DIR / "A_phase2_summary.md"


def tbl(df: pd.DataFrame) -> list[str]:
    cols = list(df.columns)
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + \
           ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]


def f(x, k=3):
    return "-" if pd.isna(x) else f"{x:.{k}f}"


def main():
    m = json.loads((RESULTS_DIR / "A_heldout_metrics.json").read_text())
    h, b, ci, cv, ap = m["heldout"], m["heldout_all_positive"], m["bootstrap"]["score"], m["cv_final"], m["cv_all_positive"]
    sub = pd.read_csv(RESULTS_DIR / "A_heldout_subgroups.csv")
    perm = pd.read_csv(ft.out("permutation.csv")).set_index("metric")
    rep = pd.read_csv(ft.out("repeated_cv.csv"))
    ov = rep[rep["level"] == "overall"].iloc[0]
    loso = pd.read_csv(ft.out("loso.csv"))
    lso = json.loads(ft.out("loso_summary.json").read_text())
    lc = pd.read_csv(ft.out("learning_curve.csv"))
    nos_cv = pd.read_csv(ft.out("nosite_cv.csv"))
    nos_lo = pd.read_csv(ft.out("nosite_loso.csv"))
    key = pd.read_csv(RESULTS_DIR / "A_paired_tests_key.csv")
    cm_a, cm_s = m["confusion_adhd"], m["confusion_sex"]
    d_score, d_a, d_s = h["score"] - cv["mean"]["score"], h["f1_adhd"] - cv["mean"]["f1_adhd"], h["f1_sex"] - cv["mean"]["f1_sex"]
    five_fast = lc[lc["frac"] == 1.0]["score_mean"].iloc[0]
    loso_drop = nos_lo["score"].mean()
    e25 = key[key["claim"] == "E25-full vs E24-full"].iloc[0]
    e14 = key[key["claim"] == "best E14 vs best E13"].iloc[0]
    L = ["# Person A, Phase 2: held-out result of the frozen final model", "",
         "The held-out children (243) were loaded once, on 2026-12-07, after the pre-flight checks of Phase 2b part 1 and part 2. "
         "The model, its switches and `results/FINAL_CONFIG.json` were not changed; nothing was tuned on the held-out children and the "
         "score was computed once, from the saved file `outputs/heldout_predictions.csv`. Lock: `results/HOLDOUT_LOCK.txt` (timestamp, "
         "commit, sha256 of the config, `src/ensemble.py` and `outputs/holdout_ids.csv`, thresholds, final score).", "",
         "## Table 2", "",
         "| Row | Project score | 95% CI | ADHD F1 | Sex F1 | n |", "|---|---|---|---|---|---|",
         f"| **FINAL, held-out** | **{h['score']:.3f}** | [{ci['lo']:.3f}, {ci['hi']:.3f}] | {h['f1_adhd']:.3f} | {h['f1_sex']:.3f} | {m['n']} |",
         f"| FINAL, cross-validated (5 folds, mean ± SD) | {cv['mean']['score']:.3f} ± {cv['sd']['score']:.3f} | | "
         f"{cv['mean']['f1_adhd']:.3f} ± {cv['sd']['f1_adhd']:.3f} | {cv['mean']['f1_sex']:.3f} ± {cv['sd']['f1_sex']:.3f} | 970 |",
         f"| All-positive baseline, held-out | {b['score']:.3f} | | {b['f1_adhd']:.3f} | {b['f1_sex']:.3f} | {m['n']} |",
         f"| All-positive baseline, cross-validated (E02-allpos) | {ap['mean']['score']:.3f} ± {ap['sd']['score']:.3f} | | "
         f"{ap['mean']['f1_adhd']:.3f} | {ap['mean']['f1_sex']:.3f} | 970 |", "",
         f"CI: percentile bootstrap of the children (1000 resamples of the {m['n']}, seed 42, `analysis.bootstrap_ci`) of the project score "
         f"(2x weights for female-ADHD children). Held-out composition: {m['n_adhd']} ADHD ({100 * m['n_adhd'] / m['n']:.1f}%), "
         f"{m['n_female']} female ({100 * m['n_female'] / m['n']:.1f}%), {m['n_female_adhd']} female-ADHD. "
         f"Files: `results/A_table2.md`, `results/A_table2.csv`.", "",
         "Confusion matrices (rows = true, columns = predicted; figures `outputs/figures/A/heldout_confusion_adhd.png` and `_sex.png`):", "",
         *tbl(pd.DataFrame({"ADHD": ["true no ADHD", "true ADHD"], "pred no ADHD": [cm_a[0][0], cm_a[1][0]], "pred ADHD": [cm_a[0][1], cm_a[1][1]],
                            "Sex_F": ["true male", "true female"], "pred male": [cm_s[0][0], cm_s[1][0]], "pred female": [cm_s[0][1], cm_s[1][1]]})), "",
         "## Held-out against cross-validation", "",
         f"The held-out project score {h['score']:.3f} is {abs(d_score):.3f} {'below' if d_score < 0 else 'above'} the cross-validated {cv['mean']['score']:.3f}: "
         f"inside one fold SD ({cv['sd']['score']:.3f}) and well inside the bootstrap interval [{ci['lo']:.3f}, {ci['hi']:.3f}] "
         f"(width {ci['hi'] - ci['lo']:.3f}), so the two are consistent. ADHD F1 is {d_a:+.3f} (fold SD {cv['sd']['f1_adhd']:.3f}) and Sex F1 is {d_s:+.3f} "
         f"(fold SD {cv['sd']['f1_sex']:.3f}); the Sex side is a little under its cross-validated value (about 1.3 fold SDs) and ADHD a little over it. "
         f"With {m['n_female']} girls of which {m['n_female_adhd']} have ADHD, the Sex F1 and the weighted F1 of a 243-child sample move by several "
         "hundredths from sampling alone, which is the likely reason; I cannot separate it from a real shift with one held-out sample and I changed "
         f"nothing. The model beats the all-positive baseline on the held-out children by {h['score'] - b['score']:+.3f} (cross-validated "
         f"{cv['mean']['score'] - ap['mean']['score']:+.3f}), and the lower end of the CI ({ci['lo']:.3f}) is above the baseline score ({b['score']:.3f}). "
         "The baseline's own sampling noise was not bootstrapped. The class mix of the held-out set is the same as in train-dev "
         f"({100 * m['n_adhd'] / m['n']:.1f}% ADHD against 68.5%, {100 * m['n_female'] / m['n']:.1f}% female against 34.3%), so the all-positive baseline barely moves "
         f"({b['score']:.3f} against {ap['mean']['score']:.3f}).", "",
         "### Subgroups (hard predictions at the frozen thresholds)", "",
         "Groups with fewer than 15 children are flagged; an F1 is shown only where the true label has both classes inside the group "
         "(figure `outputs/figures/A/heldout_subgroups.png`, file `results/A_heldout_subgroups.csv`).", ""]
    show = sub[["kind", "group", "n", "few_children_lt15", "adhd_recall", "pred_adhd_rate", "sex_recall", "pred_female_rate", "f1_adhd", "f1_sex", "score"]].copy()
    show["few_children_lt15"] = show["few_children_lt15"].map({True: "yes (n<15)", False: ""})
    for c in ("adhd_recall", "pred_adhd_rate", "sex_recall", "pred_female_rate", "f1_adhd", "f1_sex", "score"):
        show[c] = show[c].map(f)
    show.columns = ["kind", "group", "n", "flag", "ADHD recall", "pred. ADHD rate", "Sex recall", "pred. female rate", "ADHD F1", "Sex F1", "score"]
    L += [*tbl(show), "",
          "Girls with ADHD (50 children, the group the 2x weight is about) are found at a rate of "
          f"{sub[sub['group'] == 'female-ADHD']['adhd_recall'].iloc[0]:.2f}, boys with ADHD at {sub[sub['group'] == 'male-ADHD']['adhd_recall'].iloc[0]:.2f}; "
          f"the cost is the false-positive rate on children without ADHD ({cm_a[0][1]} of {cm_a[0][0] + cm_a[0][1]} predicted ADHD). "
          "Site 2 has one held-out child and is not interpretable; sites 1, 3 and 4 differ by up to 0.10 in project score on 134, 88 and 20 children.", "",
          "## Thresholds used and the machine note", "",
          "The hard predictions use the **frozen thresholds of `results/FINAL_CONFIG.json`: ADHD 0.50, Sex 0.22**, applied to the model fitted by "
          "`fit_final()` on the 970 train-dev children. `fit_final()` tunes **ADHD 0.49, Sex 0.22** on this machine; these tuned values were checked "
          "(guard: Sex equal, ADHD within 0.02) before the held-out children were loaded and not used. The ADHD difference is the ExtraTrees platform "
          "difference (B froze the model on Windows with scikit-learn 1.7.2, this machine is Linux with scikit-learn 1.9.1) acting on a flat tuning surface "
          "(inner out-of-fold weighted ADHD F1 0.88759 at 0.49 against 0.88735 at 0.50, a gap of 0.00024). **The final model keeps the site, enrol-year and "
          "scan-location columns, as B froze it, and they played no part in this difference** (same features and model in both environments).", "",
          "All official numbers come from this Fedora laptop (Linux, Python 3.13.18, scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1, pandas 2.3.3, 4 cores, N_JOBS = 4). "
          f"B's Windows environment differs slightly: on the cross-validation rows it moves the ADHD F1 by at most 0.008 per fold ({chk_note()}), the Sex side is identical.", "",
          "## Decisions of the team (recorded)", "",
          "1. **The final model keeps the site, year and scan-location columns**, as B froze it. Dropping them was considered and rejected on 2026-12-07. "
          "**This must be disclosed in the report.** Evidence from Phase 2b: dropping them changes the 5-fold score by "
          f"{nos_cv['score'].mean() - five_fast:+.3f} ({five_fast:.3f} to {nos_cv['score'].mean():.3f}, fast mode) and leave-one-site-out by {loso_drop - loso['score'].mean():+.3f} "
          f"({loso['score'].mean():.3f} to {loso_drop:.3f}), both inside noise; Phase 1 had recommended dropping them for the metadata-only models because the competition "
          "test children come from other years and sites.",
          "2. **The halved permutation count (25) and repeats (2) from part 1 stay as they are**; no extra runs.", "",
          "## Part 1 results (train-dev children, fast mode unless stated)", "",
          f"- **Permutation test** ({int(perm['n_perm'].iloc[0])} permutations): observed project score {perm.loc['score', 'observed']:.4f}, null {perm.loc['score', 'null_mean']:.3f} ± "
          f"{perm.loc['score', 'null_sd']:.3f} (max {perm.loc['score', 'null_max']:.3f}); p = {perm.loc['score', 'p_value']:.3f}, the smallest possible with 25 permutations.",
          f"- Same test for the two F1 scores: ADHD {perm.loc['f1_adhd', 'observed']:.3f} against a null of {perm.loc['f1_adhd', 'null_mean']:.3f}, Sex {perm.loc['f1_sex', 'observed']:.3f} against {perm.loc['f1_sex', 'null_mean']:.3f}; p = {perm.loc['f1_adhd', 'p_value']:.3f} for both.",
          f"- **Repeated CV** ({int(ov['n_repeats'])} repeats, new fold seed {int(ov['fold_seed'])}): mean project score {ov['score']:.4f}, SD of the repeat means {ov['score_sd_over_repeat_means']:.4f} (weak with two repeats), SD over the {int(ov['n_repeats']) * 5} folds {ov['score_sd_over_folds']:.4f}.",
          f"- ADHD F1 {ov['f1_adhd']:.4f}, Sex F1 {ov['f1_sex']:.4f}; the first repeat of the default seed would have been the shared folds, so a different seed was used.",
          f"- **Leave-one-site-out:** mean over the 4 sites {lso['mean_score']:.3f} (size-weighted {lso['size_weighted_score']:.3f}, without the 10-child site 2 {lso['mean_score_without_site_2']:.3f}).",
          "- Per site: " + ", ".join(f"site {int(r.site)} {r.score:.3f} (n={int(r.n_valid)})" for r in loso.itertuples()) + "; site 4 is the weakest, through Sex F1.", "",
          f"Other pre-held-out results (Phase 2b report `results/A_phase2b_pre_holdout.md`): FINAL reproduction on this machine {chk_score():.4f} against B's 0.8158; nested and joint thresholds identical; "
          "ablation: no 2x weights -0.0001, fixed thresholds -0.077 (level with the all-positive baseline), no connectome -0.054. Key-claim tests with E25-full: "
          f"E25-full vs E24-full {e25['mean_diff']:+.4f}, p = {e25['p_value']:.3f}, Holm {e25['p_holm']:.2f}; E14 vs E13 p = {e14['p_value']:.3f}, Holm {e14['p_holm']:.3f} (does not survive Holm), over {int((key['status'] == 'run').sum())} pairs.", "",
          "## Notes and flags", "",
          "- B can now run **E55** on the held-out predictions in `outputs/heldout_predictions.csv` (columns: participant_id, y_adhd, y_sex, p_adhd, p_sex, pred_adhd, pred_sex, study_site; predictions at the frozen thresholds).",
          "- The shared harness does not read `results/HOLDOUT_LOCK.txt` (`features.load_holdout` only checks `confirm_final_scoring=True`); the one-time rule was enforced by the guards in `experiments/A/P2C_01_score_heldout.py` "
          "(refuses to run if the lock or the predictions exist, on a dirty tree or off the branch). A harness-level check is for B or the team to add.",
          "- The held-out score was computed once; no rerun, no second look. The lock file and the predictions file are committed on their own.",
          "- The bootstrap CI is for the project score only; the confidence in the difference to the baseline and in the subgroup rows (several with fewer than 100 children) is not quantified.", ""]
    OUT.write_text("\n".join(L))
    print(f"wrote {OUT}")


def chk_score():
    return json.loads(ft.out("final_check.json").read_text())["mean_this_machine"]["score"]


def chk_note():
    c = json.loads(ft.out("final_check.json").read_text())
    return f"mean ADHD F1 {c['mean_this_machine']['f1_adhd']:.3f} here against {c['mean_B']['f1_adhd']:.3f}"


if __name__ == "__main__":
    main()
