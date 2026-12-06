# Person A, Phase 2b, part 1: analyses of the final model before the held-out set

Everything here uses the 970 train-dev children and the 5 shared folds (`results/folds.csv`) unless a section says otherwise. **The 243 held-out children were not loaded**: `load_holdout` was not called and `results/HOLDOUT_LOCK.txt` was not written. The model is B's frozen final model (`results/FINAL_CONFIG.json`: ADHD = ExtraTrees on metadata, Sex = logistic regression on metadata plus tangent space, no chain, no ensemble, 2x weights, nested thresholds). Reference: the all-positive baseline E02-allpos scores 0.738 ± 0.001; B's FINAL row scores 0.816 ± 0.014 (ADHD 0.885, Sex 0.747).

**Mode** is stated for every number. *full* = `run_final(fast=False)`; *fast* = `run_final(fast=True)` (identical outer-fold probabilities, inner thresholds from one shared preprocessing fit). The analysis helpers in `src/analysis.py` got an optional `cv_fn` argument (and checkpoints) so that the permutation test, repeated CV, leave-one-site-out and learning curve run the final model through the same code as in Phase 1.

## Software

```
python 3.13.18
sklearn 1.9.1
numpy 2.5.5
scipy 1.18.1
pandas 2.3.3
```

Platform: Linux (Fedora), 4 cores, 7.4 GB RAM, N_JOBS = 4. Tangent-space cache: `~/prml_cache/c_cache`.

## Stage wall times

| stage | minutes | status |
|---|---|---|
| 01_final_check | 12.4 | ok |
| 02_e31 | 3.8 | ok |
| 03_ablation | 5.1 | ok |
| 04_learning_curve | 29.3 | ok |
| 05_permutation | 48.5 | ok |
| 06_repeated_cv | 10.0 | ok |
| 07_loso | 4.0 | ok |
| 08_site_columns | 3.4 | ok |
| 09_late_and_tests | 0.0 | FAILED rc=1 |
| 10_figures | 0.0 | ok |
| 09_late_and_tests | 16.0 | ok |
| 10_figures | 0.0 | ok |

Stage 09 failed once (E21-late: `late_fusion_spec` is now C's stacking spec, which `run_cv` cannot fit with the 2x weights), was fixed in `experiments/A/E21_modality_ablation.py` (see section 9) and rerun; stages 1 to 8 were not repeated. Stage 04 and the permutation test ran against a partly cold tangent cache (new training subsets). The permutation count and the repeats were halved by the 300 s rule (see flags).

## 1. FINAL reproduction (full mode, `FINAL-A-check`, nothing saved to `results/rows`)

Wall time **741 s** (B reported about 216 s; cold cache for the full-mode inner fits), peak memory 2112 MB (B: 767 MB). This machine: ADHD F1 0.887 ± 0.014, Sex F1 0.747 ± 0.021, score 0.817 ± 0.014. B: ADHD 0.885 ± 0.011, Sex 0.747 ± 0.021, score 0.816 ± 0.014.

Per fold (this machine minus B):

| fold | ADHD F1 B | ADHD F1 here | ADHD diff | Sex F1 diff | score diff | t_ADHD B | t_ADHD here | t_Sex diff |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.8831 | 0.8854 | 0.0023 | 0.0 | 0.0011 | 0.45 | 0.46 | 0.0 |
| 1 | 0.896 | 0.8984 | 0.0024 | 0.0 | 0.0012 | 0.48 | 0.49 | 0.0 |
| 2 | 0.8717 | 0.87 | -0.0016 | 0.0 | -0.0008 | 0.51 | 0.47 | 0.0 |
| 3 | 0.8776 | 0.8776 | 0.0 | 0.0 | 0.0 | 0.47 | 0.47 | 0.0 |
| 4 | 0.8956 | 0.9036 | 0.008 | 0.0 | 0.004 | 0.5 | 0.51 | 0.0 |

Sex is reproduced exactly (OOF probabilities differ by at most 2.1e-14, thresholds identical). ADHD is not bit-identical: OOF probabilities differ by up to 0.043, 8 of 970 ADHD predictions flip, four of five nested ADHD thresholds move by 0.01 to 0.04, and the mean ADHD F1 is +0.0022 (score +0.0011), about a fifth of a fold SD. The per-fold ADHD F1 of this run equals my Phase 2a rows E21-meta / E21-early in every fold (0.8854, 0.8984, 0.8700, 0.8776, 0.9036), so on this machine `run_final` and `run_cv` agree exactly and the difference to B's row is B's environment (B documents it in `results/B_phase2_freeze.md` section 3: Windows, scikit-learn 1.7.2, ExtraTrees random split points). **Verdict: this machine reproduces B within 0.002 ADHD F1 and 0.001 score; Sex exactly.**

## 2. E31 on the final model: nested versus joint thresholds (full mode, same weights)

Nested side = the stage-1 run (same model and settings), joint side fitted in 226 s. Nested 0.817 ± 0.014, joint 0.817 ± 0.014, difference +0.0000 (stop rule: joint minus nested above 1 SD of the nested folds = 0.0144). Identical thresholds in 5 of 5 folds, identical tuning objective in 5 of 5, identical per-fold thresholds and scores in the two rows: True. **Verdict: nested and joint agree (difference below 1 SD).** As in Phase 1, each F1 depends on its own threshold only, so nested and joint tuning have the same optimum (the direct check on the inner out-of-fold probabilities of every fold is in `results/A_phase2b_e31_folds.csv`).

## 3. Ablation of the final model (full mode, one change at a time)

| variant | ADHD F1 | Sex F1 | project score | change vs FINAL | mean t_ADHD / t_Sex |
|---|---|---|---|---|---|
| FINAL | 0.885 ± 0.011 | 0.747 ± 0.021 | 0.816 ± 0.014 | +0.0000 | 0.48 / 0.21 |
| no-weights | 0.887 ± 0.014 | 0.745 ± 0.015 | 0.816 ± 0.011 | -0.0001 | 0.42 / 0.21 |
| fixed-threshold | 0.886 ± 0.011 | 0.593 ± 0.062 | 0.739 ± 0.026 | -0.0765 | 0.50 / 0.50 |
| no-connectome | 0.887 ± 0.014 | 0.637 ± 0.012 | 0.762 ± 0.004 | -0.0537 | 0.48 / 0.21 |
| E02-allpos | 0.850 ± 0.001 | 0.626 ± 0.002 | 0.738 ± 0.001 | -0.0780 | 0.50 / 0.50 |

FINAL and E02-allpos are the saved rows (B's FINAL, this machine's reproduction differs by +0.001). no-weights: `use_weights=False` (thresholds still tuned with the metric weights); fixed-threshold: both thresholds 0.5; no-connectome: `use_connectome=False` (the Sex model becomes the metadata-only model). Figure: `outputs/figures/A/ablation_final.png`. Reading: the connectome (+0.054) and the tuned thresholds (+0.077) carry the score; the 2x weights change nothing (-0.0001, far below one fold SD); with fixed thresholds the final model is level with the all-positive baseline (0.739 against 0.738). The ablations are single changes, not cumulative.

## 4. Learning curve (E47 on the final model; fast mode, via `learning_curve_project`)

| training children | ADHD F1 | Sex F1 | project score |
|---|---|---|---|
| 155 | 0.8737 | 0.6383 | 0.756 ± 0.017 |
| 310 | 0.881 | 0.6733 | 0.777 ± 0.018 |
| 465 | 0.8848 | 0.6972 | 0.791 ± 0.012 |
| 620 | 0.8842 | 0.7257 | 0.805 ± 0.017 |
| 776 | 0.887 | 0.7501 | 0.819 ± 0.016 |

Figure: `outputs/figures/A/learning_curve_final.png`. The curve is still rising at 776 children (+0.014 over the last step, +0.063 from 155) and the gain is almost all Sex F1 (0.638 to 0.750); ADHD F1 is flat from 465 children. Unlike the metadata-only curve of Phase 1 (+0.013 over the range), the curve has not flattened for the Sex model. At 100 percent the fast-mode score is 0.8186 against 0.8169 in full mode (same ADHD, Sex F1 0.7501 against 0.7468: the shared inner pass gives slightly more optimistic thresholds).

## 5. Permutation test (A7 on the final model; fast mode, 25 permutations)

| metric | observed | null mean ± SD | null max | p |
|---|---|---|---|---|
| f1_adhd | 0.887 | 0.849 ± 0.001 | 0.8496 | 0.0385 |
| f1_sex | 0.7501 | 0.459 ± 0.020 | 0.496 | 0.0385 |
| score | 0.8186 | 0.654 ± 0.010 | 0.6725 | 0.0385 |

**Observed project score 0.8186 (fast mode; FINAL in full mode is 0.8169). Permutation p = 0.0385**, which is the smallest value possible with 25 permutations (1/26); no permutation reached the observed score (null maximum 0.672). The (ADHD, Sex_F) pair was shuffled across children, same folds, 2x weights, nested thresholds. Total 48 min. The permutation null (0.654) is far below the all-positive baseline 0.738, whereas the Phase 1 null for the metadata-only LR sat at 0.734; the reason was not investigated (only the p-value is used here).

## 6. Repeated CV (E40 on the final model; fast mode, 2 repeats, fold seed 1042)

| repeat | ADHD F1 | Sex F1 | project score |
|---|---|---|---|
| 0 | 0.8842 | 0.7355 | 0.8098 |
| 1 | 0.8833 | 0.7465 | 0.8149 |

**Mean project score 0.8124; SD of the repeat means 0.0036; SD over all 10 folds 0.0178** (ADHD F1 0.8837, Sex F1 0.7410). RepeatedStratifiedKFold(5) on the joint label with a new seed (1042). With the default seed 42 the first repeat is exactly the shared 5-fold partition (checked: identical assignment), so repeat 0 of the Phase 1 E40 was the shared folds; the new seed gives partitions that agree with the shared folds on about 19 percent of the children (chance level). With two repeats the SD of the repeat means is a very weak estimate.

## 7. Leave-one-site-out (E42 on the final model; fast mode)

| site | n | ADHD F1 | Sex F1 | project score |
|---|---|---|---|---|
| 1 | 518 | 0.872 | 0.699 | 0.786 |
| 2 | 10 | 0.957 | 0.714 | 0.835 |
| 3 | 342 | 0.893 | 0.729 | 0.811 |
| 4 | 100 | 0.88 | 0.574 | 0.727 |

**Mean over the 4 sites 0.7898**; size-weighted 0.7890; mean without site 2 (10 children) 0.7746. The shared 5-fold score is 0.8158. Site 2 is not interpretable. Site 4 (100 children) is the weakest, through Sex F1 (0.574). The final model keeps the enrol-year, site and scan-location columns, so a held-out site is an unseen category for them.

## 8. E42 second half and the other Phase 1 analyses

Phase 1 E42 ran the model with the site columns kept and dropped. The final model keeps them, so the same two analyses were run (fast mode) with the three columns removed inside both pipelines (`final_tools.drop_site_spec`; the sex tangent-space block is unchanged).

| variant | 5-fold score (fast) | LOSO mean | LOSO size-weighted | LOSO mean without site 2 |
|---|---|---|---|---|
| site columns kept (final model) | 0.819 ± 0.016 | 0.790 | 0.789 | 0.775 |
| site columns dropped | 0.812 ± 0.012 | 0.789 | 0.787 | 0.773 |

| site | n | ADHD F1 (dropped) | Sex F1 (dropped) | project score (dropped) |
|---|---|---|---|---|
| 1 | 518 | 0.874 | 0.699 | 0.787 |
| 2 | 10 | 0.957 | 0.714 | 0.835 |
| 3 | 342 | 0.877 | 0.729 | 0.803 |
| 4 | 100 | 0.885 | 0.574 | 0.73 |

Dropping the columns changes the 5-fold score by -0.006 (inside one fold SD) and leaves leave-one-site-out unchanged (0.789 against 0.790), the same conclusion as Phase 1: no measurable benefit from keeping the columns. Whether the final model should drop them (the Phase 1 design decision for the competition test children, who come from other years and sites) is for the team to decide; I did not change the frozen model.

**Mapping of the named analyses.** E47, A7, E40 and E42 are stages 4, 5, 6 and 7 (+8). Not repeated because the question is settled or only defined for the Phase 1 baselines: the A7 runs on the E03 spec, the E40 runs on the E03 and E18-lr-drop specs (they compared metadata-only variants), the E47 and E42 runs on the PPB-lr-iterative spec.

**A13** is defined in `experiments/A/A13_calibration_plot.py` (reliability curves of the out-of-fold probabilities, there for the E29 calibration rows). It was run on the saved FINAL out-of-fold probabilities (no refit): `outputs/figures/A/calibration_final.png`; Brier ADHD 0.150, Sex 0.158. The E29 comparison between calibration methods is not repeated (the final model has no calibration step).

## 9. E21-late and the key-claim tests

**E21-late** (row saved, git.dirty = False, commit 530e821; same settings as the other E21 rows: 2x weights, nested thresholds, `run_cv`): ADHD 0.871 ± 0.015, Sex 0.747 ± 0.030, score 0.809 ± 0.011. **Deviation:** `models_sex.late_fusion_spec` is now C's stacking spec (the spec of row E20-late); `run_cv` cannot pass the 2x weights through a `StackingClassifier` (it raises), so it cannot be an E21 row, and it would duplicate E20-late. C's summary points to `average_fusion_spec` (probability average of the metadata and the connectome model, weight 0.5, both targets) for the modality ablation; E21-late uses that. The full stacking late fusion is E20-late (0.819).

**Key-claim tests** (`results/A_paired_tests_key.csv`; Nadeau-Bengio corrected paired t-test on the per-fold scores, 4 df; difference = a minus b; Holm over the pairs that ran):

| claim | a | b | mean a | mean b | diff | p | p Holm |
|---|---|---|---|---|---|---|---|
| E10-weights vs E04 | E10-weights | E04 | 0.6316 | 0.6144 | 0.0172 | 0.1682 | 1.0 |
| E11-nested vs best E10 | E11-nested | E10-weights | 0.7175 | 0.6316 | 0.0859 | 0.001 | 0.0121 |
| best E13 vs E05 | E13-pca100 | E05 | 0.7814 | 0.5403 | 0.2412 | 0.0003 | 0.0042 |
| best E14 vs E05 | E14-best-lr-C0.01 | E05 | 0.8102 | 0.5403 | 0.2699 | 0.0007 | 0.0088 |
| best E14 vs best E13 | E14-best-lr-C0.01 | E13-pca100 | 0.8102 | 0.7814 | 0.0288 | 0.0234 | 0.164 |
| E19-chain vs E19-nochain | E19-chain | E19-nochain | 0.8158 | 0.8158 | 0.0 | 0.9879 | 1.0 |
| E20-late vs E20-early | E20-late | E20-early | 0.8192 | 0.7972 | 0.022 | 0.0168 | 0.1342 |
| E24-full vs best single row | E24-full | E21-early | 0.8111 | 0.8169 | -0.0058 | 0.3061 | 1.0 |
| E21-early vs E21-meta | E21-early | E21-meta | 0.8169 | 0.7621 | 0.0548 | 0.0018 | 0.0199 |
| E21-conn vs E21-meta | E21-conn | E21-meta | 0.7959 | 0.7621 | 0.0339 | 0.0079 | 0.0715 |
| E21-early vs E21-conn | E21-early | E21-conn | 0.8169 | 0.7959 | 0.021 | 0.0062 | 0.062 |
| E21-late vs E21-early | E21-late | E21-early | 0.809 | 0.8169 | -0.0079 | 0.1852 | 1.0 |
| FINAL vs E24-full | FINAL | E24-full | 0.8158 | 0.8111 | 0.0047 | 0.3363 | 1.0 |
| FINAL vs E21-early | FINAL | E21-early | 0.8158 | 0.8169 | -0.0011 | 0.4167 | 1.0 |

Not run: E25-full vs E24-full (missing E25-full).

**E14 vs E13 (best E14 = E14-best-lr-C0.01, best E13 = E13-pca100): p = 0.0234, Holm 0.1640 over 14 tests: it does NOT survive Holm** (it did not in Phase 2a either: Holm 0.141 over 8 tests). The tests that survive Holm at 0.05 are E11-nested vs E10, E13 and E14 against E05, and E21-early over E21-meta. FINAL is level with the ensemble row E24-full (+0.005, Holm 1.0) and with E21-early (the same two models run through `run_cv`: -0.001). E20-late (0.819) is nominally the highest row but is 0.003 above FINAL, inside one fold SD (not tested). Two definitions changed: 'best single row' for the E24-full test now excludes FINAL (still E21-early), and three pairs were added (E21-late vs E21-early, FINAL vs E24-full, FINAL vs E21-early), which raises the Holm penalty of the old pairs slightly. FINAL was chosen after seeing these rows, so the pairs involving it are descriptive. A8 has to be rerun when E25-full exists.

## 10. Figures (`outputs/figures/A/`)

`fig1_scores_main.png` (+ caption `.txt`; main rows only, 1226 px wide), `per_fold_draft.png` (FINAL and E21-late included), `ablation_final.png`, `learning_curve_final.png`, `calibration_final.png`. The earlier all-rows chart `fig1_scores_draft.png` is left in place (11,000 px wide) and should not be used in the report.

## Open flags and skipped items

1. **Halving rule fired on a cold cache.** The full FINAL run took 741 s (above 300 s), mostly cold tangent fits; the warm full run in stage 2 took 226 s. The rule was applied as written: 25 permutations (smallest p 0.038 instead of 0.020) and 2 repeats instead of 3. With the cache now warm the full 50 permutations (about 1.5 h) and 3 repeats would be possible if you want them; say so.
2. **The final model keeps the site, year and scan-location columns** (ET and LR both use `meta_clean` in full), against the Phase 1 design decision; stage 8: dropping them changes the 5-fold score by -0.006 and leave-one-site-out by -0.001 (both inside noise). Decision needed before the held-out step.
3. **ADHD is not bit-identical to B** (environment, see section 1). My rows (E21, this stage 1) agree with each other exactly.
4. **E21-late is the probability-averaging fusion, not `late_fusion_spec`** (section 9).
5. **E25-full is not delivered**: its pair is skipped; rerun `experiments/A/A8_key_tests.py` when it exists.
6. **Fast-mode numbers** (sections 4 to 8) are slightly optimistic for Sex F1 relative to the full mode (+0.003 at 776 children); compare them with the fast 5-fold figure, not with FINAL in full mode.
7. **Site 2 has 10 train-dev children**; its LOSO score is not interpretable, so the mean without site 2 is also given.
8. A8's added pairs change the Holm adjustment of the older pairs (the E14 vs E13 verdict is the same either way).
9. Phase 1 E40 repeat 0 equalled the shared folds (default seed); noted, not rerun.
10. In fast mode the preprocessing (including the tangent reference mean) is fitted once per outer fold without labels and shared by the inner folds; this is B's documented reduction.
11. Not repeated (section 8): the E03 / E18-lr-drop / PPB-lr-iterative versions of A7, E40, E42 and E47, and the E29 calibration-method comparison. A13 was run on FINAL only. No other definition of A13 exists in the repo.
