# Person A, Phase 2a summary (E21 modality ablation, key-claim tests, figure drafts)

Train-dev children only (970), the 5 shared folds, mean ± SD over folds. The held-out set was never loaded and `results/HOLDOUT_LOCK.txt` was not written. Reference throughout: E02-allpos, every child predicted ADHD and female, project score **0.738 ± 0.001** (ADHD F1 0.850, Sex F1 0.626, Sex accuracy 0.343).

## What ran

- **Gate 2a**: `best_adhd_spec`, `best_meta_sex_spec`, `models_sex.best_sex_spec`, `best_connectome_spec('adhd')` and `best_connectome_spec('sex')` all returned specs (nothing raised `NotImplementedError`).
- **E21-meta, E21-conn, E21-early** (`experiments/A/E21_modality_ablation.py`, `sample_weight='2x'`, `threshold='nested'`, `focus='both'`). Full table and per-row threshold diagnostics: `results/A_E21.md`.
- **Key-claim paired tests** (`experiments/A/A8_key_tests.py`): 8 pairs run, 4 skipped. `results/A_paired_tests_key.csv`.
- **Figures** (`outputs/figures/A/`): `fig1_scores_draft.png` (A2, all 122 rows including E02-allpos, caption in `fig1_scores_draft.txt`) and `per_fold_draft.png` (A6, E02-allpos, E03, E11-nested, E14-best-lr-C0.01 and the three E21 rows). The bar chart is 8131 px wide because it shows every row; it is a draft for inspection, not for the report.

## What was skipped and why

- **E21-late**: `models_sex.late_fusion_spec` does not exist in `src/models_sex.py`.
- **E21-early, ADHD side**: neither `results/C_phase1_summary.md` nor `results/C_phase2_summary.md` names a `conn_spec(..., with_meta=True)` for ADHD (the phase 2 summary does not exist). As specified, the ADHD model is `best_adhd_spec()`, so E21-early has exactly the same ADHD predictions as E21-meta and differs only on Sex_F.
- Four of the twelve key pairs: E19-chain vs E19-nochain, E20-late vs E20-early, E24-full vs best single row, E25-full vs E24-full (rows missing, listed below).

## E21 reading

| Row | ADHD F1 | Sex F1 | Project score | Sex threshold at 0.20 (folds) | Predicted female | Sex acc (all-female 0.343) |
|---|---|---|---|---|---|---|
| E21-meta | 0.887 ± 0.014 | 0.637 ± 0.012 | 0.762 ± 0.004 | 3 of 5 | 0.913 | 0.403 |
| E21-conn | 0.850 ± 0.002 | 0.742 ± 0.028 | 0.796 ± 0.014 | 3 of 5 | 0.445 | 0.745 |
| E21-early | 0.887 ± 0.014 | 0.747 ± 0.021 | 0.817 ± 0.014 | 3 of 5 | 0.438 | 0.753 |

- **Metadata carries ADHD, the connectome carries Sex_F.** Metadata beats the all-ADHD baseline by +0.037 ADHD F1; the connectome-only ADHD model predicts 99.5% of children ADHD and equals the baseline (0.850). The connectome beats metadata on Sex_F by about +0.105 F1; adding metadata to the connectome changes Sex F1 by +0.005, inside one SD.
- **The Sex F1 of E21-meta is not signal.** It predicts 91% of children female, and its F1 is +0.011 over all-female, less than its fold SD. A Sex threshold at the 0.20 floor means "everyone female" only for a model that barely separates the classes, as in E21-meta. In E21-conn and E21-early the threshold also reaches 0.20 in 3 of 5 folds but only about 44% of children are predicted female, so the predicted-female rate, not the threshold, is the check to report.
- **Best combination**: metadata for ADHD plus connectome for Sex_F (E21-early). Fusion itself adds nothing for Sex_F.

## Key-claim paired tests (Nadeau-Bengio, per-fold project score, difference a - b, Holm over the 8 pairs run)

| Claim | a | b | mean a | mean b | diff | p | p Holm | Status |
|---|---|---|---|---|---|---|---|---|
| E10-weights vs E04 | E10-weights | E04 | 0.632 | 0.614 | +0.017 | 0.168 | 0.168 | run |
| E11-nested vs best E10 | E11-nested | E10-weights | 0.717 | 0.632 | +0.086 | 0.0010 | 0.0060 | run |
| best E13 vs E05 | E13-pca100 | E05 | 0.781 | 0.540 | +0.241 | 0.0003 | 0.0024 | run |
| best E14 vs E05 | E14-best-lr-C0.01 | E05 | 0.810 | 0.540 | +0.270 | 0.0007 | 0.0047 | run |
| best E14 vs best E13 | E14-best-lr-C0.01 | E13-pca100 | 0.810 | 0.781 | +0.029 | 0.023 | 0.047 | run |
| E19-chain vs E19-nochain | | | | | | | | skipped (E19-chain, E19-nochain) |
| E20-late vs E20-early | | | | | | | | skipped (E20-late, E20-early) |
| E24-full vs best single row | E24-full | E21-early | | | | | | skipped (E24-full) |
| E25-full vs E24-full | | | | | | | | skipped (E25-full, E24-full) |
| E21-early vs E21-meta | E21-early | E21-meta | 0.817 | 0.762 | +0.055 | 0.0018 | 0.0090 | run |
| E21-conn vs E21-meta | E21-conn | E21-meta | 0.796 | 0.762 | +0.034 | 0.0079 | 0.0248 | run |
| E21-early vs E21-conn | E21-early | E21-conn | 0.817 | 0.796 | +0.021 | 0.0062 | 0.0248 | run |

Caveats for reading these: "best X" is the highest mean project score among rows whose id starts with X. E13/E14 vs E05 compare rows that differ in weights and thresholds as well as features (E05 is `none/fixed`, E13 and E14 are `2x/nested`), so those two tests do not isolate the connectome. E10-weights vs E04 is not significant (an effect of +0.017 within noise). The E24-full test uses E21-early as the "best single row" (highest-scoring row not starting with E19, E20, E24 or E25); the definition is in the script docstring.

## Notes on reproducibility

- A tangent-space cache (`C_CACHE_DIR`) was used for E21-conn and E21-early; the first attempt wrote it to the `/tmp` tmpfs, which filled up and killed the run. The run was restarted with the cache under `~/prml_cache/c_cache` (outside the repo); the cache was not deleted and is reused by the Phase 2b runs. E21-meta was kept from the first attempt (it finished before the failure). Cached fits are the same function outputs, so the numbers are unaffected.
- The row JSONs of **E21-conn and E21-early record `git.dirty = true`**: while they ran I created further scripts under `experiments/A/` (paired tests, figure drafts, report), which were still uncommitted. Their commit is `98310ac`, which holds the E21 script they ran; the E21 script itself was committed first as required, and E21-meta records a clean tree. The dirty flag does not reflect any change to code those rows used. Rerunning them (about 50 min) would give a clean record; say if you want that.

## Rows still missing for the final Table 1 and the paired tests

Named in the key-claim pair list and not yet saved: **E19-chain, E19-nochain, E20-early, E20-late, E24-full, E25-full**, and **E21-late** (needs `models_sex.late_fusion_spec`). The repository holds no list of the final Table 1 ids, so these are only the ids my pair list refers to; B's E24-meta and E25-meta exist but are metadata-only, not the "-full" rows. `ensemble.final_specs` still raises `NotImplementedError` (B), and an ADHD early-fusion spec from C is not named in either C summary.
