"""Writes results/A_phase1_summary.md and refreshes outputs/figures/A/fig1_scores_draft.png from the saved rows."""
import numpy as np
import pandas as pd

from src import features, results
from src.config import FIG_DIR, RESULTS_DIR
from src.metrics import score_components
from src.plots import plot_project_scores

R = RESULTS_DIR


def f3(x):
    return f"{x:.3f}"


def pm(r, k):
    return f"{r['mean'][k]:.3f} ± {r['sd'][k]:.3f}"


def main():
    rows = [r for r in results.load_rows() if r["owner"] == "A"]
    by = {r["exp_id"]: r for r in rows}
    caption = plot_project_scores([r["exp_id"] for r in rows], FIG_DIR / "A" / "fig1_scores_draft.png")

    # trivial reference: predict everyone ADHD and everyone female (all-positive), per validation fold
    X = features.load_features(["meta_clean"])
    ya, ys = (v.to_numpy() for v in features.get_labels(X.index))
    fo = features.get_folds(X.index).to_numpy()
    triv = pd.DataFrame([score_components(ya[fo == k], ys[fo == k], np.ones((fo == k).sum()),
                                          np.ones((fo == k).sum())) for k in range(5)])
    nested = [f for r in rows if r["settings"]["threshold"] == "nested" for f in r["folds"]]
    edge = sum(f["t_sex"] <= 0.2 + 1e-9 for f in nested)

    pt = pd.read_csv(R / "A_paired_tests_phase1.csv")
    perm = pd.read_csv(R / "A_permutation_phase1.csv")
    rep = pd.read_csv(R / "A_repeated_cv_phase1.csv")
    loso = pd.read_csv(R / "A_loso_phase1.csv")
    lc = pd.read_csv(R / "A_learning_curve_phase1.csv")
    chk = pd.read_csv(R / "A_E31_threshold_check.csv")
    drift = pd.read_csv(R / "A_drift.csv")

    L = ["# Person A, Phase 1 summary (metadata preprocessing, validation, statistics)", "",
         "All rows: `run_cv`, owner A, 970 train-dev children, the 5 shared folds, mean ± SD over folds. "
         "The held-out set was never loaded. Rows from P1 on use 2x weights and nested thresholds; "
         "E02, E03 and E31-fixed use fixed 0.5 thresholds (E02 and E03 also no weights).", "",
         "## 1. Reference point: predicting everyone positive", "",
         f"Predicting every child as ADHD and as female scores **{triv['score'].mean():.3f} ± {triv['score'].std(ddof=1):.3f}** "
         f"(ADHD F1 {triv['f1_adhd'].mean():.3f}, Sex F1 {triv['f1_sex'].mean():.3f}) with the project weights. "
         "This is far above E02 (0.425, the most-frequent-class dummy predicts male for Sex_F) and explains much of "
         "every P1 number: the nested threshold for Sex_F sits at the lower edge of the grid (0.20, "
         f"i.e. everyone predicted female) in {edge} of {len(nested)} fold fits of the nested rows. "
         "Read each score as a gain over 0.738, not over 0.425 or E03.", "",
         "## 2. Table 1 (all A rows)", "",
         "| Row | Description | Weights / threshold | ADHD F1 | Sex F1 | Project score | ADHD acc | Sex acc |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["settings"]
        L.append(f"| {r['exp_id']} | {r['description']} | {s['sample_weight']} / {s['threshold']} | "
                 f"{pm(r, 'f1_adhd')} | {pm(r, 'f1_sex')} | {pm(r, 'score')} | {f3(r['mean']['acc_adhd'])} | "
                 f"{f3(r['mean']['acc_sex'])} |")
    dirty = [r["exp_id"] for r in rows if r["git"]["dirty"]]
    L += ["", f"Rows recorded with uncommitted src/experiments changes: {', '.join(dirty) if dirty else 'none'}. "
          "Identical rows by construction (same spec and settings, kept because the plan lists them separately): "
          "E17-lgbm-native = E18-keep = PPC-lgbm-native; E17-lr-median = E18-lr-keep = PPC-lr-onehot; "
          "E18-lr-drop = E29-lr-none = E31-nested; E29-lgbm-none = E17-lgbm-indicator.", "",
          "Figure: `outputs/figures/A/fig1_scores_draft.png`. Caption: " + caption, "",
          "## 3. Recommendation (RECOMMENDED_META in src/preprocessing.py)", "",
          "Rule: a variant replaces the family default only if it beats the default's mean project score under the "
          "same settings by more than one fold SD of the default row. Same-settings defaults: lgbm = E17-lgbm-native "
          "(native NaN, native categoricals), lr = E17-lr-median (median, one-hot, standard scaler).", "",
          "| Family | Choice | Evidence (variant minus default; default SD) |", "|---|---|---|"]
    sd = {"lgbm": by["E17-lgbm-native"]["sd"]["score"], "lr": by["E17-lr-median"]["sd"]["score"]}
    d = lambda a, b: by[a]["mean"]["score"] - by[b]["mean"]["score"]  # noqa: E731
    L += [f"| lgbm | impute native | indicator {d('E17-lgbm-indicator','E17-lgbm-native'):+.4f}, median {d('E17-lgbm-median','E17-lgbm-native'):+.4f}, KNN {d('PPB-lgbm-knn','E17-lgbm-native'):+.4f}, iterative {d('PPB-lgbm-iterative','E17-lgbm-native'):+.4f}, group {d('PPB-lgbm-group','E17-lgbm-native'):+.4f}; none above {sd['lgbm']:.4f} |",
          f"| lgbm | encode native | one-hot {d('PPC-lgbm-onehot','E17-lgbm-native'):+.4f}, ordinal {d('PPC-lgbm-ordinal','E17-lgbm-native'):+.4f}, target {d('PPC-lgbm-target','E17-lgbm-native'):+.4f}; none above {sd['lgbm']:.4f} |",
          f"| lgbm | site columns dropped | E18-drop {d('E18-drop','E18-keep'):+.4f} (not worse than E18-keep); design decision, see below |",
          f"| lgbm | calibration isotonic | E29-lgbm-native-isotonic {d('E29-lgbm-native-isotonic','E17-lgbm-native'):+.4f} and sigmoid {d('E29-lgbm-native-sigmoid','E17-lgbm-native'):+.4f} (above {sd['lgbm']:.4f}); on the indicator spec isotonic {d('E29-lgbm-isotonic','E29-lgbm-none'):+.4f}, sigmoid {d('E29-lgbm-sigmoid','E29-lgbm-none'):+.4f} over E29-lgbm-none. Corrected t-test vs default p = {pt[(pt.exp_a=='E29-lgbm-native-isotonic')&(pt.comparison=='vs_family_default_same_settings')].p_value.iloc[0]:.2f}; Brier ADHD {by['E29-lgbm-none']['mean']['brier_adhd']:.3f} -> {by['E29-lgbm-isotonic']['mean']['brier_adhd']:.3f}, Sex {by['E29-lgbm-none']['mean']['brier_sex']:.3f} -> {by['E29-lgbm-isotonic']['mean']['brier_sex']:.3f} |",
          f"| lr | impute median, encode one-hot, scale standard | iterative {d('PPB-lr-iterative','E17-lr-median'):+.4f}, indicator {d('E17-lr-indicator','E17-lr-median'):+.4f}, KNN {d('PPB-lr-knn','E17-lr-median'):+.4f}, group {d('PPB-lr-group','E17-lr-median'):+.4f}; ordinal {d('PPC-lr-ordinal','E17-lr-median'):+.4f}, rare {d('PPC-lr-rare','E17-lr-median'):+.4f}; robust {d('PPG-lr-robust','E17-lr-median'):+.4f}, quantile {d('PPG-lr-quantile','E17-lr-median'):+.4f}; none above {sd['lr']:.4f} |",
          f"| lr | site columns dropped | E18-lr-drop {d('E18-lr-drop','E18-lr-keep'):+.4f} (not worse than E18-lr-keep; below {sd['lr']:.4f}); design decision, see below |",
          f"| lr | calibration none | isotonic {d('E29-lr-isotonic','E29-lr-none'):+.4f}, sigmoid {d('E29-lr-sigmoid','E29-lr-none'):+.4f} against E29-lr-none; Brier ADHD {by['E29-lr-none']['mean']['brier_adhd']:.3f} -> {by['E29-lr-isotonic']['mean']['brier_adhd']:.3f}, Sex {by['E29-lr-none']['mean']['brier_sex']:.3f} -> {by['E29-lr-isotonic']['mean']['brier_sex']:.3f} |",
          "",
          "No variant is significant after Holm correction (`results/A_paired_tests_phase1.csv`, smallest corrected "
          f"p = {pt[pt.comparison=='vs_family_default_same_settings'].p_holm.min():.2f}); the lgbm calibration choice "
          "is the only one above the one-SD rule and its uncorrected p is 0.06 to 0.14. Everything else is within noise, "
          "which is why the defaults stay.", "",
          "**Design decision (site columns).** `drop_site=True` for both families in RECOMMENDED_META: enrol year, "
          "study site and scan location are dropped because the competition test children come from other years and "
          "sites. Train-only evidence: E18-drop and E18-lr-drop are not worse than E18-keep and E18-lr-keep in CV "
          "(+0.002 lgbm, +0.003 lr), and E42 leave-one-site-out shows no benefit from keeping the columns. The "
          "adversarial-validation check (AUC 1.00 with these columns, 0.83 without) used only the INPUTS of the "
          "unlabeled competition test set, never its labels; this must be disclosed in the report. It is a design "
          "decision, not a learned parameter.", "",
          "**Caution (sex target).** On metadata the Sex_F gain over the all-female prediction is small "
          f"(best lr Sex F1 {by['E18-lr-drop']['mean']['f1_sex']:.3f} vs {triv['f1_sex'].mean():.3f}), and calibrated "
          "lgbm reaches its score by moving the threshold to the same all-female regime (Sex accuracy "
          f"{by['E29-lgbm-native-isotonic']['mean']['acc_sex']:.3f}; all-female accuracy is 0.343). "
          "The sex signal has to come from the connectome.", "",
          "## 4. Statistical analyses", ""]
    p = perm.set_index(["model", "metric"])
    L += ["**A7 permutation test (n_perm = 100, the (ADHD, Sex_F) label pair shuffled across children, same folds; "
          "smallest possible p = 1/101 = 0.0099).**", "",
          "| Model | Settings | Metric | Observed | Null mean ± SD | p |", "|---|---|---|---|---|---|"]
    for _, q in perm.iterrows():
        L.append(f"| {q['model']} | {q.sample_weight} / {q.threshold} | {q.metric} | {q.observed:.3f} | "
                 f"{q.null_mean:.3f} ± {q.null_sd:.3f} | {q.p_value:.3f} |")
    L += ["", "All project-score p-values are at the minimum, but under 2x/nested the null mean is already 0.734 "
          "(the null model also learns the all-positive thresholds), so the real gain is about 0.025. "
          "Sex F1 is separated from its null too (0.634 vs 0.620 ± 0.004 for the E03 spec, null maximum 0.630), "
          "so the metadata carries a real but small Sex_F signal of about +0.014 F1.", "",
          "**A8 corrected paired t-tests** (Nadeau-Bengio, per-fold project scores, 4 degrees of freedom): "
          "`results/A_paired_tests_phase1.csv`, two comparison types (`vs_E03`, `vs_family_default_same_settings`). "
          "Every P1+ row beats E03 (corrected p <= 0.016, Holm <= 0.046), but that comparison also changes weights and thresholds. "
          "Against the same-settings family defaults no row has p < 0.05.", "",
          "**E31 threshold method check.** E31-fixed / -nested / -joint on E18-lr-drop: "
          f"{pm(by['E31-fixed'],'score')} / {pm(by['E31-nested'],'score')} / {pm(by['E31-joint'],'score')}. "
          "With this metric each F1 depends only on its own threshold, so nested and joint share the optimum. "
          f"Confirmed on the tuning data of every fold: identical thresholds in {int(chk.same_thresholds.sum())} of "
          f"{len(chk)} folds, identical tuning objective in {int(chk.same_objective.sum())} of {len(chk)}, and the two "
          "rows have identical per-fold thresholds and scores. Any difference could only come from tie-breaking "
          "(nested prefers the threshold closest to 0.5, joint the first grid maximum); none occurred. "
          "The Sex_F threshold is at the 0.20 grid edge in 3 of 5 folds (see section 1).", "",
          "**E40 repeated CV** (5 x 5-fold, joint-label stratification, P1 settings; `A_repeated_cv_phase1.csv`):", "",
          "| Model | Mean score (25 folds) | SD over 25 folds | SD of 5 repeat means |", "|---|---|---|---|"]
    for _, q in rep[rep.level == "overall"].iterrows():
        L.append(f"| {q.model} | {q.score:.4f} | {q.score_sd_over_25_folds:.4f} | {q.score_sd_over_5_repeat_means:.4f} |")
    L += ["", "The three specs differ by 0.002, so the ranking among the LR variants in the single split is noise.", "",
          "**E42 leave-one-site-out** (best meta spec PPB-lr-iterative; `A_loso_phase1.csv`):", "",
          "| Site columns | Site | n | Project score |", "|---|---|---|---|"]
    for _, q in loso.iterrows():
        L.append(f"| {q.site_columns} | {int(q.site)} | {int(q.n_valid)} | {q.score:.3f} |")
    for sc in ("kept", "dropped"):
        g = loso[loso.site_columns == sc]
        L.append(f"| {sc}: mean over sites / size-weighted | | | {g.score.mean():.3f} / {(g.score * g.n_valid).sum() / g.n_valid.sum():.3f} |")
    L += ["", "Site 2 has 10 children (not interpretable). Unseen sites score about the same as the random folds "
          "(0.74 to 0.77), again close to the 0.738 reference, with no clear benefit from keeping or dropping the site columns.", "",
          "**E47 learning curve** (PPB-lr-iterative; `A_learning_curve_phase1.csv`, figure `learning_curve_draft.png`):", "",
          "| Training children | Project score |", "|---|---|"]
    for fr, g in lc.groupby("frac"):
        L.append(f"| {g.n_train.mean():.0f} | {g.score.mean():.4f} ± {g.score.std(ddof=1):.4f} |")
    L += ["", "The curve rises only 0.013 from 155 to 776 children, so more rows alone would not change the metadata result much.", "",
          "**PP-A drift** (`A_drift.csv`, reused from the EDA saved results): adversarial AUC "
          + "; ".join(f"{r.column} {r.statistic:.2f}" for _, r in drift[drift.test == 'adversarial_auc'].iterrows()) + ".", "",
          "## 5. Reductions, failures, deviations", "",
          "- No run was reduced: the longest job (A7, 100 permutations x 3 models) took 13 minutes in total.",
          "- `PPC-lr-ordinal` first crashed: an inner fold had a race level unseen in training, which the ordinal encoder "
          "turned into NaN and LogisticRegression rejects. Fixed in `meta_spec` (median imputation after the ordinal encoder, "
          "logistic regression only); a test now covers unseen levels for every encoder. The other rows are unaffected "
          "(the fix touches only that combination). The row's recorded commit differs from the others for that reason.",
          "- Rows added beyond the plan (cheap, needed for the recommendation): `E18-lr-keep` and `E18-lr-drop` (site decision "
          "for logistic regression) and `E29-lgbm-native-isotonic` / `-sigmoid` (calibration of the exact recommended lgbm "
          "preprocessing; the planned E29 rows calibrated the indicator variant).",
          "- E42 and A7 use the best row at the time (E18-lr-drop for A7, PPB-lr-iterative for E40/E42/E47); the two differ "
          "by 0.0006, far inside noise. E40 also includes the E18-lr-drop spec.",
          "- E47 runs each fold through `cross_validate_specs` with a two-fold frame (fold 0 = the real validation fold, "
          "fold 1 = the training subsample, discarded), so no new CV loop was written.",
          "- No shared harness file was changed. The `TargetEncoder` FutureWarning (sklearn 1.9, `random_state`) is filtered in "
          "`experiments/A/common.py`; `make_encoder` still passes `random_state`.",
          "- `A8` was run twice (after P2 and at the end); the CSV holds the final run with every A row.",
          "- `bootstrap_ci` (A5) is implemented and unit-tested on synthetic data only; it was not run on any real predictions.", ""]
    (R / "A_phase1_summary.md").write_text("\n".join(L))
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
