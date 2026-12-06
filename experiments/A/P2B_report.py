"""Builds results/A_phase2b_pre_holdout.md from the saved Phase 2b outputs (tables are computed, the text is fixed).

    python -m experiments.A.P2B_report
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from experiments.A import final_tools as ft
from src import results
from src.config import RESULTS_DIR

OUT = RESULTS_DIR / "A_phase2b_pre_holdout.md"


def f3(x):
    return f"{x:.3f}"


def pm(m, s):
    return f"{m:.3f} ± {s:.3f}"


def table(df: pd.DataFrame) -> list[str]:
    cols = list(df.columns)
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + \
           ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]


def main():
    out = ft.out
    chk = json.loads(out("final_check.json").read_text())
    chk_f = pd.read_csv(out("final_check_folds.csv"))
    e31 = json.loads(out("e31.json").read_text())
    e31_f = pd.read_csv(out("e31_folds.csv"))
    abl = pd.read_csv(out("ablation.csv"))
    lc = pd.read_csv(out("learning_curve.csv"))
    perm = pd.read_csv(out("permutation.csv"))
    rep = pd.read_csv(out("repeated_cv.csv"))
    loso = pd.read_csv(out("loso.csv"))
    loso_s = json.loads(out("loso_summary.json").read_text())
    nos_cv = pd.read_csv(out("nosite_cv.csv"))
    nos_lo = pd.read_csv(out("nosite_loso.csv"))
    times = pd.read_csv(out("stage_times.csv"))
    key = pd.read_csv(RESULTS_DIR / "A_paired_tests_key.csv")
    versions = out("versions.txt").read_text().strip().splitlines()
    late = results.load_rows(["E21-late"])[0]
    fin = results.load_rows(["FINAL"])[0]
    allpos = results.load_rows(["E02-allpos"])[0]

    L = ["# Person A, Phase 2b, part 1: analyses of the final model before the held-out set", "",
         "Everything here uses the 970 train-dev children and the 5 shared folds (`results/folds.csv`) unless a section "
         "says otherwise. **The 243 held-out children were not loaded**: `load_holdout` was not called and "
         "`results/HOLDOUT_LOCK.txt` was not written. The model is B's frozen final model "
         "(`results/FINAL_CONFIG.json`: ADHD = ExtraTrees on metadata, Sex = logistic regression on metadata plus tangent "
         "space, no chain, no ensemble, 2x weights, nested thresholds). Reference: the all-positive baseline E02-allpos "
         f"scores {pm(allpos['mean']['score'], allpos['sd']['score'])}; B's FINAL row scores "
         f"{pm(fin['mean']['score'], fin['sd']['score'])} (ADHD {f3(fin['mean']['f1_adhd'])}, Sex {f3(fin['mean']['f1_sex'])}).",
         "",
         "**Mode** is stated for every number. *full* = `run_final(fast=False)`; *fast* = `run_final(fast=True)` "
         "(identical outer-fold probabilities, inner thresholds from one shared preprocessing fit). The analysis "
         "helpers in `src/analysis.py` got an optional `cv_fn` argument (and checkpoints) so that the permutation test, "
         "repeated CV, leave-one-site-out and learning curve run the final model through the same code as in Phase 1.",
         "", "## Software", "", "```", *versions, "```", "",
         "Platform: Linux (Fedora), 4 cores, 7.4 GB RAM, N_JOBS = 4. Tangent-space cache: `~/prml_cache/c_cache`.", ""]

    # stage times
    ok = times[times["status"] == "ok"].copy()
    L += ["## Stage wall times", "", *table(pd.DataFrame({
        "stage": times["stage"], "minutes": (times["seconds"] / 60).round(1), "status": times["status"]})), "",
          "Stage 09 failed once (E21-late: `late_fusion_spec` is now C's stacking spec, which `run_cv` cannot fit with the "
          "2x weights), was fixed in `experiments/A/E21_modality_ablation.py` (see section 9) and rerun; stages 1 to 8 "
          "were not repeated. Stage 04 and the permutation test ran against a partly cold tangent cache (new training "
          "subsets). The permutation count and the repeats were halved by the 300 s rule (see flags).", ""]

    # stage 1
    d = chk_f
    L += ["## 1. FINAL reproduction (full mode, `FINAL-A-check`, nothing saved to `results/rows`)", "",
          f"Wall time **{chk['seconds']:.0f} s** (B reported about 216 s; cold cache for the full-mode inner fits), "
          f"peak memory {chk['peak_mb']:.0f} MB (B: 767 MB). This machine: ADHD F1 {pm(chk['mean_this_machine']['f1_adhd'], chk['sd_this_machine']['f1_adhd'])}, "
          f"Sex F1 {pm(chk['mean_this_machine']['f1_sex'], chk['sd_this_machine']['f1_sex'])}, score "
          f"{pm(chk['mean_this_machine']['score'], chk['sd_this_machine']['score'])}. B: ADHD {pm(chk['mean_B']['f1_adhd'], chk['sd_B']['f1_adhd'])}, "
          f"Sex {pm(chk['mean_B']['f1_sex'], chk['sd_B']['f1_sex'])}, score {pm(chk['mean_B']['score'], chk['sd_B']['score'])}.", "",
          "Per fold (this machine minus B):", "",
          *table(pd.DataFrame({"fold": d["fold"], "ADHD F1 B": d["f1_adhd_B"].round(4),
                               "ADHD F1 here": d["f1_adhd_this_machine"].round(4), "ADHD diff": d["f1_adhd_diff"].round(4),
                               "Sex F1 diff": d["f1_sex_diff"].round(4), "score diff": d["score_diff"].round(4),
                               "t_ADHD B": d["t_adhd_B"].round(2), "t_ADHD here": d["t_adhd_this_machine"].round(2),
                               "t_Sex diff": d["t_sex_diff"].round(2)})), "",
          f"Sex is reproduced exactly (OOF probabilities differ by at most {chk['max_abs_diff_oof_probability']['p_sex']:.1e}, "
          f"thresholds identical). ADHD is not bit-identical: OOF probabilities differ by up to "
          f"{chk['max_abs_diff_oof_probability']['p_adhd']:.3f}, {chk['n_oof_predictions_that_differ']['pred_adhd']} of 970 ADHD "
          "predictions flip, four of five nested ADHD thresholds move by 0.01 to 0.04, and the mean ADHD F1 is "
          f"{chk['mean_this_machine']['f1_adhd'] - chk['mean_B']['f1_adhd']:+.4f} (score {chk['mean_this_machine']['score'] - chk['mean_B']['score']:+.4f}), "
          "about a fifth of a fold SD. The per-fold ADHD F1 of this run equals my Phase 2a rows E21-meta / E21-early in every "
          "fold (0.8854, 0.8984, 0.8700, 0.8776, 0.9036), so on this machine `run_final` and `run_cv` agree exactly and the "
          "difference to B's row is B's environment (B documents it in `results/B_phase2_freeze.md` section 3: Windows, "
          "scikit-learn 1.7.2, ExtraTrees random split points). **Verdict: this machine reproduces B within 0.002 ADHD F1 "
          "and 0.001 score; Sex exactly.**", ""]

    # stage 2
    L += ["## 2. E31 on the final model: nested versus joint thresholds (full mode, same weights)", "",
          f"Nested side = the stage-1 run (same model and settings), joint side fitted in {e31['seconds']:.0f} s. "
          f"Nested {pm(e31['mean_nested'], e31['sd_nested'])}, joint {pm(e31['mean_joint'], e31['sd_joint'])}, "
          f"difference {e31['diff_joint_minus_nested']:+.4f} (stop rule: joint minus nested above 1 SD of the nested folds = "
          f"{e31['sd_nested']:.4f}). Identical thresholds in {e31['folds_same_thresholds']} of 5 folds, identical tuning "
          f"objective in {e31['folds_same_objective']} of 5, identical per-fold thresholds and scores in the two rows: "
          f"{e31['rows_same_thresholds_and_scores']}. **Verdict: {e31['verdict']}.** As in Phase 1, each F1 depends on its own "
          "threshold only, so nested and joint tuning have the same optimum (the direct check on the inner out-of-fold "
          "probabilities of every fold is in `results/A_phase2b_e31_folds.csv`).", ""]

    # stage 3
    g = abl.groupby("variant")
    order = ["FINAL", "no-weights", "fixed-threshold", "no-connectome", "E02-allpos"]
    rows = []
    for v in order:
        x = g.get_group(v)
        rows.append({"variant": v, "ADHD F1": pm(x["f1_adhd"].mean(), x["f1_adhd"].std()),
                     "Sex F1": pm(x["f1_sex"].mean(), x["f1_sex"].std()),
                     "project score": pm(x["score"].mean(), x["score"].std()),
                     "change vs FINAL": f"{x['score'].mean() - g.get_group('FINAL')['score'].mean():+.4f}",
                     "mean t_ADHD / t_Sex": f"{x['t_adhd'].mean():.2f} / {x['t_sex'].mean():.2f}"})
    L += ["## 3. Ablation of the final model (full mode, one change at a time)", "", *table(pd.DataFrame(rows)), "",
          "FINAL and E02-allpos are the saved rows (B's FINAL, this machine's reproduction differs by +0.001). "
          "no-weights: `use_weights=False` (thresholds still tuned with the metric weights); fixed-threshold: both "
          "thresholds 0.5; no-connectome: `use_connectome=False` (the Sex model becomes the metadata-only model). Figure: "
          "`outputs/figures/A/ablation_final.png`. Reading: the connectome (+0.054) and the tuned thresholds (+0.077) carry "
          "the score; the 2x weights change nothing (-0.0001, far below one fold SD); with fixed thresholds the final model "
          f"is level with the all-positive baseline ({g.get_group('fixed-threshold')['score'].mean():.3f} against "
          f"{g.get_group('E02-allpos')['score'].mean():.3f}). The ablations are single changes, not cumulative.", ""]

    # stage 4
    L += ["## 4. Learning curve (E47 on the final model; fast mode, via `learning_curve_project`)", "",
          *table(pd.DataFrame({"training children": lc["n_train"].astype(int), "ADHD F1": lc["f1_adhd_mean"].round(4),
                               "Sex F1": lc["f1_sex_mean"].round(4),
                               "project score": [pm(a, b) for a, b in zip(lc["score_mean"], lc["score_sd"])]})), "",
          "Figure: `outputs/figures/A/learning_curve_final.png`. The curve is still rising at 776 children "
          f"(+{lc['score_mean'].iloc[-1] - lc['score_mean'].iloc[-2]:.3f} over the last step, +{lc['score_mean'].iloc[-1] - lc['score_mean'].iloc[0]:.3f} "
          "from 155) and the gain is almost all Sex F1 (0.638 to 0.750); ADHD F1 is flat from 465 children. "
          "Unlike the metadata-only curve of Phase 1 (+0.013 over the range), the curve has not flattened for the Sex model. "
          "At 100 percent the fast-mode score is 0.8186 against 0.8169 in full mode (same ADHD, Sex F1 0.7501 against 0.7468: the shared inner "
          "pass gives slightly more optimistic thresholds).", ""]

    # stage 5
    p = perm.set_index("metric")
    n_perm = int(perm["n_perm"].iloc[0])
    L += [f"## 5. Permutation test (A7 on the final model; fast mode, {n_perm} permutations)", "",
          *table(pd.DataFrame({"metric": perm["metric"], "observed": perm["observed"].round(4),
                               "null mean ± SD": [pm(a, b) for a, b in zip(perm["null_mean"], perm["null_sd"])],
                               "null max": perm["null_max"].round(4), "p": perm["p_value"].round(4)})), "",
          f"**Observed project score {p.loc['score', 'observed']:.4f} (fast mode; FINAL in full mode is 0.8169). "
          f"Permutation p = {p.loc['score', 'p_value']:.4f}**, which is the smallest value possible with {n_perm} "
          f"permutations (1/{n_perm + 1}); no permutation reached the observed score (null maximum {p.loc['score', 'null_max']:.3f}). "
          "The (ADHD, Sex_F) pair was shuffled across children, same folds, 2x weights, nested thresholds. Total "
          f"{p.loc['score', 'seconds_total'] / 60:.0f} min. The permutation null (0.654) is far below the all-positive baseline "
          "0.738, whereas the Phase 1 null for the metadata-only LR sat at 0.734; the reason was not investigated "
          "(only the p-value is used here).", ""]

    # stage 6
    ov = rep[rep["level"] == "overall"].iloc[0]
    rp = rep[rep["level"] == "repeat"]
    L += [f"## 6. Repeated CV (E40 on the final model; fast mode, {int(ov['n_repeats'])} repeats, fold seed {int(ov['fold_seed'])})", "",
          *table(pd.DataFrame({"repeat": rp["repeat"].astype(int), "ADHD F1": rp["f1_adhd"].round(4),
                               "Sex F1": rp["f1_sex"].round(4), "project score": rp["score"].round(4)})), "",
          f"**Mean project score {ov['score']:.4f}; SD of the repeat means {ov['score_sd_over_repeat_means']:.4f}; SD over all "
          f"{int(ov['n_repeats']) * 5} folds {ov['score_sd_over_folds']:.4f}** (ADHD F1 {ov['f1_adhd']:.4f}, Sex F1 {ov['f1_sex']:.4f}). "
          "RepeatedStratifiedKFold(5) on the joint label with a new seed (1042). With the default seed 42 the first repeat is "
          "exactly the shared 5-fold partition (checked: identical assignment), so repeat 0 of the Phase 1 E40 was the shared folds; the new seed "
          "gives partitions that agree with the shared folds on about 19 percent of the children (chance level). With two repeats the "
          "SD of the repeat means is a very weak estimate.", ""]

    # stage 7 and 8
    def site_tab(d):
        return pd.DataFrame({"site": d["site"].astype(int), "n": d["n_valid"].astype(int), "ADHD F1": d["f1_adhd"].round(3),
                             "Sex F1": d["f1_sex"].round(3), "project score": d["score"].round(3)})

    def means(d):
        return d["score"].mean(), (d["score"] * d["n_valid"]).sum() / d["n_valid"].sum(), d[d["site"] != 2]["score"].mean()

    mk, mw, m2 = means(loso)
    nk, nw, n2 = means(nos_lo)
    L += ["## 7. Leave-one-site-out (E42 on the final model; fast mode)", "", *table(site_tab(loso)), "",
          f"**Mean over the 4 sites {mk:.4f}**; size-weighted {mw:.4f}; mean without site 2 (10 children) {m2:.4f}. "
          f"The shared 5-fold score is {fin['mean']['score']:.4f}. Site 2 is not interpretable. Site 4 (100 children) is the "
          "weakest, through Sex F1 (0.574). The final model keeps the enrol-year, site and scan-location columns, so a held-out site "
          "is an unseen category for them.", "",
          "## 8. E42 second half and the other Phase 1 analyses", "",
          "Phase 1 E42 ran the model with the site columns kept and dropped. The final model keeps them, so the same two analyses "
          "were run (fast mode) with the three columns removed inside both pipelines "
          "(`final_tools.drop_site_spec`; the sex tangent-space block is unchanged).", "",
          *table(pd.DataFrame({
              "variant": ["site columns kept (final model)", "site columns dropped"],
              "5-fold score (fast)": [pm(lc[lc['frac'] == 1.0]['score_mean'].iloc[0], lc[lc['frac'] == 1.0]['score_sd'].iloc[0]),
                                      pm(nos_cv['score'].mean(), nos_cv['score'].std())],
              "LOSO mean": [f3(mk), f3(nk)], "LOSO size-weighted": [f3(mw), f3(nw)], "LOSO mean without site 2": [f3(m2), f3(n2)]})), "",
          *table(site_tab(nos_lo).rename(columns=lambda c: c if c in ("site", "n") else c + " (dropped)")), "",
          "Dropping the columns changes the 5-fold score by -0.006 (inside one fold SD) and leaves leave-one-site-out unchanged "
          "(0.789 against 0.790), the same conclusion as Phase 1: no measurable benefit from keeping the columns. Whether the final model "
          "should drop them (the Phase 1 design decision for the competition test children, who come from other years and sites) is for "
          "the team to decide; I did not change the frozen model.", "",
          "**Mapping of the named analyses.** E47, A7, E40 and E42 are stages 4, 5, 6 and 7 (+8). Not repeated because the question is "
          "settled or only defined for the Phase 1 baselines: the A7 runs on the E03 spec, the E40 runs on the E03 and E18-lr-drop "
          "specs (they compared metadata-only variants), the E47 and E42 runs on the PPB-lr-iterative spec.", "",
          "**A13** is defined in `experiments/A/A13_calibration_plot.py` (reliability curves of the out-of-fold probabilities, "
          "there for the E29 calibration rows). It was run on the saved FINAL out-of-fold probabilities (no refit): "
          "`outputs/figures/A/calibration_final.png`; Brier ADHD "
          f"{fin['mean']['brier_adhd']:.3f}, Sex {fin['mean']['brier_sex']:.3f}. The E29 comparison between calibration methods is "
          "not repeated (the final model has no calibration step).", ""]

    # stage 9
    L += ["## 9. E21-late and the key-claim tests", "",
          f"**E21-late** (row saved, git.dirty = {late['git']['dirty']}, commit {late['git']['commit'][:7]}; same settings as the other E21 rows: "
          f"2x weights, nested thresholds, `run_cv`): ADHD {pm(late['mean']['f1_adhd'], late['sd']['f1_adhd'])}, Sex "
          f"{pm(late['mean']['f1_sex'], late['sd']['f1_sex'])}, score {pm(late['mean']['score'], late['sd']['score'])}. "
          "**Deviation:** `models_sex.late_fusion_spec` is now C's stacking spec (the spec of row E20-late); `run_cv` cannot pass the 2x weights "
          "through a `StackingClassifier` (it raises), so it cannot be an E21 row, and it would duplicate E20-late. C's summary points to "
          "`average_fusion_spec` (probability average of the metadata and the connectome model, weight 0.5, both targets) for the "
          "modality ablation; E21-late uses that. The full stacking late fusion is E20-late (0.819).", "",
          "**Key-claim tests** (`results/A_paired_tests_key.csv`; Nadeau-Bengio corrected paired t-test on the per-fold scores, 4 df; "
          "difference = a minus b; Holm over the pairs that ran):", ""]
    k = key.copy()
    ran = k[k["status"] == "run"]
    L += [*table(pd.DataFrame({"claim": ran["claim"], "a": ran["exp_a"], "b": ran["exp_b"], "mean a": ran["mean_a"].round(4),
                               "mean b": ran["mean_b"].round(4), "diff": ran["mean_diff"].round(4),
                               "p": ran["p_value"].round(4), "p Holm": ran["p_holm"].round(4)})), ""]
    sk = k[k["status"] != "run"]
    if len(sk):
        L += ["Not run: " + "; ".join(f"{r.claim} (missing {r.missing})" for r in sk.itertuples()) + ".", ""]
    e = ran[ran["claim"] == "best E14 vs best E13"].iloc[0]
    L += [f"**E14 vs E13 (best E14 = {e['exp_a']}, best E13 = {e['exp_b']}): p = {e['p_value']:.4f}, Holm {e['p_holm']:.4f} over "
          f"{len(ran)} tests: it does NOT survive Holm** (it did not in Phase 2a either: Holm 0.141 over 8 tests). The tests that survive "
          "Holm at 0.05 are E11-nested vs E10, E13 and E14 against E05, and E21-early over E21-meta. "
          "FINAL is level with the ensemble row E24-full (+0.005, Holm 1.0) and with E21-early (the same two models run through `run_cv`: "
          "-0.001). E20-late (0.819) is nominally the highest row but is 0.003 above FINAL, inside one fold SD (not tested). Two definitions changed: 'best single row' "
          "for the E24-full test now excludes FINAL (still E21-early), and three pairs were added (E21-late vs E21-early, FINAL vs E24-full, "
          "FINAL vs E21-early), which raises the Holm penalty of the old pairs slightly. FINAL was chosen after seeing these rows, so the pairs "
          "involving it are descriptive. A8 has to be rerun when E25-full exists.", ""]

    # stage 10
    L += ["## 10. Figures (`outputs/figures/A/`)", "",
          "`fig1_scores_main.png` (+ caption `.txt`; main rows only, 1226 px wide), `per_fold_draft.png` (FINAL and E21-late included), "
          "`ablation_final.png`, `learning_curve_final.png`, `calibration_final.png`. The earlier all-rows chart `fig1_scores_draft.png` "
          "is left in place (11,000 px wide) and should not be used in the report.", ""]

    # flags
    L += ["## Open flags and skipped items", "",
          f"1. **Halving rule fired on a cold cache.** The full FINAL run took {chk['seconds']:.0f} s (above 300 s), mostly cold tangent fits; "
          f"the warm full run in stage 2 took {e31['seconds']:.0f} s. The rule was applied as written: {n_perm} permutations "
          f"(smallest p {1 / (n_perm + 1):.3f} instead of 0.020) and {int(ov['n_repeats'])} repeats instead of 3. With the cache now warm "
          "the full 50 permutations (about 1.5 h) and 3 repeats would be possible if you want them; say so.",
          "2. **The final model keeps the site, year and scan-location columns** (ET and LR both use `meta_clean` in full), against the "
          "Phase 1 design decision; stage 8: dropping them changes the 5-fold score by -0.006 and leave-one-site-out by -0.001 (both inside noise). Decision needed before the held-out step.",
          "3. **ADHD is not bit-identical to B** (environment, see section 1). My rows (E21, this stage 1) agree with each other exactly.",
          "4. **E21-late is the probability-averaging fusion, not `late_fusion_spec`** (section 9).",
          "5. **E25-full is not delivered**: its pair is skipped; rerun `experiments/A/A8_key_tests.py` when it exists.",
          "6. **Fast-mode numbers** (sections 4 to 8) are slightly optimistic for Sex F1 relative to the full mode (+0.003 at 776 children); "
          "compare them with the fast 5-fold figure, not with FINAL in full mode.",
          "7. **Site 2 has 10 train-dev children**; its LOSO score is not interpretable, so the mean without site 2 is also given.",
          "8. A8's added pairs change the Holm adjustment of the older pairs (the E14 vs E13 verdict is the same either way).",
          "9. Phase 1 E40 repeat 0 equalled the shared folds (default seed); noted, not rerun.",
          "10. In fast mode the preprocessing (including the tangent reference mean) is fitted once per outer fold without labels and shared by the inner folds; this is B's documented reduction.",
          "11. Not repeated (section 8): the E03 / E18-lr-drop / PPB-lr-iterative versions of A7, E40, E42 and E47, and the E29 calibration-method comparison. A13 was run on FINAL only. No other definition of A13 exists in the repo.", ""]
    OUT.write_text("\n".join(L))
    print(f"wrote {OUT} ({len(L)} lines)")


if __name__ == "__main__":
    main()
