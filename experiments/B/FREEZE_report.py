"""Step 5: write results/B_phase2_freeze.md from the saved rows and measurement files (B phase 2).

    python -m experiments.B.FREEZE_report
"""
from __future__ import annotations

import json

import numpy as np

from src import features, report_adhd, results
from src.config import RESULTS_DIR

ROWS = ["E19-nochain", "E19-chain", "E19-fused-early", "E19-fused-late", "E19-sex-late", "E24-full", "FINAL"]
REFS = ["E21-meta", "E21-conn", "E21-early"]


def J(name):
    return json.loads((RESULTS_DIR / name).read_text())


def main():
    prof, timing, fast, choice = J("B_phase2_profile.json"), J("B_phase2_timing.json"), J("B_phase2_fast.json"), J("B_phase2_choice.json")
    cfg, late = J("FINAL_CONFIG.json"), None
    r = {e: results.load_rows([e])[0] for e in ROWS + REFS}
    fm = lambda e, k: f"{r[e]['mean'][k]:.3f} ± {r[e]['sd'][k]:.3f}"  # noqa: E731
    d = [a["f1_adhd"] - b["f1_adhd"] for a, b in zip(r["E19-chain"]["folds"], r["E19-nochain"]["folds"])]
    dd = [a["f1_adhd"] - b["f1_adhd"] for a, b in zip(r["E19-nochain"]["folds"], r["E21-early"]["folds"])]
    ds = [a["f1_sex"] - b["f1_sex"] for a, b in zip(r["E19-nochain"]["folds"], r["E21-early"]["folds"])]
    oof = results.load_oof("FINAL")
    ya, ys = features.get_labels(oof.index)
    ya, ys = ya.loc[oof.index].to_numpy(), ys.loc[oof.index].to_numpy()
    late = results_csv = None
    import pandas as pd
    lw = pd.read_csv(RESULTS_DIR / "B_E19_late_weight.csv")
    fr = fast["fast_real_labels"]
    full_cold_s = 25 * 152                      # 25 tangent fits, mean 152 s each (warm-up logs, 4 processes in parallel)
    sex_diag = report_adhd.sex_threshold_diagnostics(ROWS + REFS)
    sex_diag["sex_acc"] = sex_diag["sex_acc"].map("{:.3f}".format)
    sex_diag["pred_female"] = sex_diag["pred_female"].map("{:.3f}".format)
    sex_diag["mean_t_sex"] = sex_diag["mean_t_sex"].map("{:.3f}".format)
    ch = lambda t: choice[t]  # noqa: E731

    md = f"""# Person B, Phase 2: the frozen final model

Train-dev children only (970), the 5 shared folds, mean ± sample SD over folds, `sample_weight='2x'`,
`threshold='nested'`. The held-out set was never loaded and `results/HOLDOUT_LOCK.txt` does not exist. Reference:
E02-allpos (everyone ADHD and female) scores 0.738 (ADHD F1 0.850, Sex F1 0.626, Sex accuracy 0.343); E21-early,
the reference to beat, scores 0.817 ± 0.014.

## 1. Result in one paragraph

**The final model is E21-early re-implemented as `ensemble.run_final`: ExtraTrees on the metadata for ADHD
(`best_adhd_spec`), metadata + tangent-space connectome logistic regression for Sex_F (`best_sex_spec`), no chain, no
fusion for ADHD, no voting.** FINAL scores ADHD F1 {fm('FINAL', 'f1_adhd')}, Sex F1 {fm('FINAL', 'f1_sex')}, project
score {fm('FINAL', 'score')} (E21-early in A's environment: {fm('E21-early', 'score')}). Nothing built in this phase
beat it beyond one fold SD: the chain, early/late ADHD fusion and the lean soft votes all land within noise or below.
The remaining ADHD error is not recoverable from the connectome with these models, and the remaining Sex error is not
recoverable from metadata.

## 2. Table 1 rows of this branch (owner B)

{report_adhd.table1_markdown(ROWS)}

For reference, A's E21 rows:

{report_adhd.table1_markdown(REFS)}

E20-early / E20-late (C's fusion rows) do not exist on main, so none were created. `E19-sex-late` is an extra row I
created because the freeze rule lists `late_fusion_spec('sex')` as a Sex candidate and A's E21-late was never run.

## 3. Step 1: the sex -> ADHD chain

* **E19-chain vs E19-nochain**: ADHD F1 {fm('E19-chain', 'f1_adhd')} vs {fm('E19-nochain', 'f1_adhd')}. Per-fold
  differences (chain minus nochain): {', '.join(f'{x:+.4f}' for x in d)}; mean {np.mean(d):+.4f}. The chain does not help.
  Sex is the same model in both rows (same probabilities), so its F1 is identical.
* **E19-nochain vs E21-early** (`results/B_E19_vs_E21early.csv`): Sex F1 is identical in every fold (probabilities agree
  to 1e-14, thresholds identical). ADHD F1 differs by {', '.join(f'{x:+.4f}' for x in dd)} per fold (mean {np.mean(dd):+.4f},
  0.885 vs 0.887; Sex difference {np.mean(ds):+.4f}). **The gap is the environment, not the runner.** In this Anaconda
  environment (scikit-learn 1.7.2, numpy 2.3.5, Windows) the shared harness `run_cv` itself gives ADHD probabilities that
  differ from A's saved E21-meta by up to 0.043 (correlation 0.9990), although it is the same code path; `FinalModel`
  equals `run_cv` in this environment to 4e-16, with identical thresholds. So the runner is not the cause; the likely
  cause is the different environment (platform and library builds) acting on ExtraTrees' random split points, which I did not
  isolate further. The Phase 1 summary already noted that rows are not bit-identical across environments. It is far inside one fold SD (0.011).
* Chain details (docstring of `FinalModel`): one inner StratifiedKFold(4, SEED) pass over the joint label on the training
  rows gives the out-of-fold P(female); that single pass provides the sex threshold, the Platt (sigmoid) calibrator
  and the chain feature of the training rows. The sex model fitted on all training rows gives the calibrated P(female) of
  the validation rows. The true sex label is never a feature (test `test_chain_column_is_calibrated_oof_probability_not_the_label`).
  Approximation: the ADHD threshold's inner folds reuse that chain feature as given, so the chain feature of an
  inner-training row came from a sex model that had seen the inner-validation rows' sex labels. Only the ADHD
  threshold is affected, slightly, and the outer validation rows are never involved.

## 4. Step 2: ADHD fusion specs (for A)

`ensemble.fused_adhd_spec(kind)`:

* `'early'` = `conn_spec('adhd','tangent','lr', with_meta=True, shrinkage=0.2, C=0.01)`, row **E19-fused-early**: ADHD F1
  {fm('E19-fused-early', 'f1_adhd')}. It is **worse** than metadata alone ({fm('E19-nochain', 'f1_adhd')}) and equals the
  all-ADHD baseline 0.850 (it predicts ADHD for {results.load_oof('E19-fused-early')['pred_adhd'].mean():.1%} of children; ADHD accuracy
  {r['E19-fused-early']['mean']['acc_adhd']:.3f}): one strongly regularised linear model on metadata plus 20,100 tangent features behaves like the
  connectome-only model (E21-conn, 0.850).
* `'late'` = `late_fusion_spec('adhd', weight=w, meta=best_adhd_spec(), conn=best_connectome_spec('adhd'))`, row
  **E19-fused-late**: ADHD F1 {fm('E19-fused-late', 'f1_adhd')}. w chosen from {{0.5, 0.8, 0.9}} by one cheap comparison
  without refitting (a weighted mean of the saved OOF probabilities of E21-meta and E21-conn; threshold of fold k tuned on the
  other folds; `results/B_E19_late_weight.csv`):

{lw.round(4).to_markdown(index=False)}

  w = 0.9 is chosen (and it is the default of `fused_adhd_spec('late')`). The row beats metadata alone by
  {r['E19-fused-late']['mean']['f1_adhd'] - r['E19-nochain']['mean']['f1_adhd']:+.4f}, far less than one SD: a tie, not
  an improvement. The connectome adds nothing for ADHD in any form tried.

## 5. Step 3: E24-full (lean soft voting)

* ADHD: equal-weight vote of the top-3 diverse metadata families of `results/B_choices.json` (lr_l2, tuned et =
  `best_adhd_spec`, catboost). The better fused row (E19-fused-late) did not beat E19-nochain by more than one SD
  (+{r['E19-fused-late']['mean']['f1_adhd'] - r['E19-nochain']['mean']['f1_adhd']:.4f} vs SD {r['E19-nochain']['sd']['f1_adhd']:.4f}), so it is **not** a member.
* Sex: equal-weight vote of `best_sex_spec()` and `best_meta_sex_spec()` (lr_en, the top metadata Sex family).
* Built on `models_sex.LateFusionClassifier`, which already takes N members and routes the 2x weights to each, through
  `ensemble.soft_vote_spec` (no edit to models_sex.py). The whole row took {r['E24-full']['settings']['elapsed_seconds']:.0f} s
  (warm cache), so no member was cut.
* E24-full: ADHD {fm('E24-full', 'f1_adhd')}, Sex {fm('E24-full', 'f1_sex')}, score {fm('E24-full', 'score')}: Sex is
  0.008 lower than `best_sex_spec` alone, inside one SD; its mean nested Sex threshold is 0.33 (0.21 for `best_sex_spec`),
  so the metadata member changes the probability scale; I did not investigate the cause further.

## 6. Step 4: which configuration was frozen, and why

Rule: per target take the best of nochain, chain, fused-early/late, E24-full (Sex: best_sex_spec, late_fusion_spec('sex'),
E24-full) by weighted F1; if a simpler option is within one fold SD of the best (the best row's SD), take the simplest
one (no chain < chain < fused < ensemble). Script: `experiments/B/FREEZE_select.py`, output `results/B_phase2_choice.json`.

* **ADHD: no chain, ExtraTrees on metadata (`best_adhd_spec`).** Best row is E19-fused-late, {ch('adhd')['best_mean']:.4f} ±
  {ch('adhd')['best_sd']:.4f}; a simpler option counts if it is at least {ch('adhd')['threshold_for_simpler']:.4f}; E19-nochain
  scores {ch('adhd')['table'][0]['mean']:.4f}, so the simplest option wins. Chain {ch('adhd')['table'][1]['mean']:.4f},
  fused-early {ch('adhd')['table'][2]['mean']:.4f}, fused-late {ch('adhd')['table'][3]['mean']:.4f}, vote {ch('adhd')['table'][4]['mean']:.4f}.
* **Sex: `best_sex_spec` (metadata + tangent space -> LR C=0.01).** Best row is E19-sex-late, {ch('sex')['best_mean']:.4f} ±
  {ch('sex')['best_sd']:.4f}, which is the same mean as E19-nochain's {ch('sex')['table'][0]['mean']:.4f} with a larger SD;
  the vote is {ch('sex')['table'][2]['mean']:.4f}. Simplest wins.
* Frozen thresholds: per fold ADHD {', '.join(f'{t:.2f}' for t in cfg['thresholds']['per_fold_t_adhd'])}, Sex
  {', '.join(f'{t:.2f}' for t in cfg['thresholds']['per_fold_t_sex'])}. `fit_final` (all 970 children, one inner pass): ADHD
  {cfg['thresholds']['fit_final_t_adhd']:.2f}, Sex {cfg['thresholds']['fit_final_t_sex']:.2f}.
* FINAL confusion matrices (out-of-fold): `outputs/figures/B/confusion_FINAL_adhd.png`, `confusion_FINAL_sex.png`. ADHD:
  predicted positive {oof['pred_adhd'].mean():.3f}, accuracy {(oof['pred_adhd'].to_numpy() == ya).mean():.3f}; Sex: predicted female
  {oof['pred_sex'].mean():.3f}, accuracy {(oof['pred_sex'].to_numpy() == ys).mean():.3f}.
* Config: `results/FINAL_CONFIG.json` (members, parameters, thresholds, switches, seeds, commit).

### Is the Sex F1 real? Predicted-female rate and floor-threshold folds for every Sex row

All-female Sex accuracy is 0.343. A threshold at the 0.20 floor only means "everyone female" for a model that barely
separates the classes (E21-meta, 91% predicted female); the tangent-space rows hit the floor in 3 of 5 folds but predict
female for only 44% of children and reach accuracy 0.75.

{sex_diag.to_markdown(index=False)}

## 7. Time and memory

Measured on this laptop (Windows, 22 logical cores, 33 GB RAM of which about 9-13 GB were free), `N_JOBS=4`.

| Measurement | Value |
|---|---|
| One cold fit of `best_sex_spec()` (776 training rows, empty cache) | {prof['sex_cold_s']:.0f} s (peak {prof['peak_mb_after_cold_sex']:.0f} MB) |
| Same fit, warm (cache hit) | {prof['sex_warm_s']:.1f} s |
| Cold fit with `mean_maxiter=1` | {prof['sex_maxiter1_cold_s']:.0f} s ({prof['sex_cold_s'] / prof['sex_maxiter1_cold_s']:.1f}x faster only) |
| One fit of `best_adhd_spec()` | {prof['adhd_fit_s']:.1f} s |
| **T: one full `run_final()`, warm cache** | **{timing['run_final_seconds']:.0f} s** ({', '.join(f'{s:.0f}' for s in timing['per_fold_seconds'])} s per fold), peak {timing['run_final_peak_mb']:.0f} MB |
| One full `run_final()`, cold cache (estimate: 25 cold tangent fits per label type, about 152 s each in the warm-up) | about {full_cold_s / 60:.0f} min, peak about 1.7 GB |
| **T: one `run_final(fast=True)`, cold labels-free cache** (5 cold fits) | **{fr['seconds']:.0f} s**, peak {fr['peak_mb']:.0f} MB |
| `run_final(fast=True)`, warm labels-free cache | {fast['fast_real_labels_again']['seconds']:.0f} s |
| `run_final(fast=True)`, permuted labels (cache hit: the labels-free key does not depend on the labels) | {fast['fast_permuted_labels']['seconds']:.0f} s |

Peak memory comes from `psutil` peak working set (`resource` does not exist on Windows; `ensemble.peak_memory_mb` uses
`resource.getrusage` where available). The tangent-space cache (`C_CACHE_DIR`, 12 GB at the end) was under
`~/.cache/b_phase2_tangent`, outside the repository and /tmp, and is not committed. The cache key contains the training rows
AND the labels of the memoised step, so a full-mode run on permuted labels is always cold.

## 8. Fast mode

`run_final(fast=True)`: the sex model's whole preprocessing (median impute, one-hot, scaling, tangent-space projection with
the Riemannian reference mean) is fitted **once per outer fold, without labels**, on all outer-training rows; the inner
folds (threshold and chain passes) only refit the logistic regression on rows of the transformed matrix. Valid because every
step before the model is unsupervised; the outer validation rows never enter. The inner out-of-fold probabilities become
slightly optimistic (inner-validation rows took part in the unsupervised statistics), and only the thresholds depend on them.

| Option | Speed | Verdict |
|---|---|---|
| `conn_spec(..., mean_maxiter=1)` | {prof['sex_cold_s'] / prof['sex_maxiter1_cold_s']:.1f}x per cold fit (fixed costs dominate: shrinkage, log maps of 776 matrices) | below 3x, rejected |
| **labels-free shared preprocessing (kept)** | 5 cold fits instead of 25: {full_cold_s / fr['seconds']:.1f}x cold-to-cold (about {full_cold_s / 60:.0f} min ESTIMATED for the full run as 25 fits x 152 s, versus {fr['seconds'] / 60:.0f} min measured); a permuted-label run is about {full_cold_s / fast['fast_permuted_labels']['seconds']:.0f}x faster ({fast['fast_permuted_labels']['seconds']:.0f} s measured, versus the same estimated cold time, because a full run on permuted labels never hits the cache); warm-to-warm only {timing['run_final_seconds'] / fast['fast_real_labels_again']['seconds']:.1f}x | kept |

Fidelity on the real labels: project score {fr['score_fast']:.4f} versus {fr['score_full']:.4f} for the full run (difference
{fr['score_diff']:+.4f}, one fold SD of FINAL is {fr['full_score_sd']:.4f}); ADHD F1 identical ({fr['f1_adhd_fast']:.4f}), Sex F1
{fr['f1_sex_fast']:.4f} (full {r['FINAL']['mean']['f1_sex']:.4f}). Correlation of the pooled OOF probabilities with the full run:
ADHD {fr['corr_p_adhd']:.4f}, Sex {fr['corr_p_sex']:.4f}. **That 1.000 is by construction**: the OOF probabilities come from the
outer-fold fit, which is the same model in both modes; the only difference is the thresholds. So the
correlation criterion is met trivially and the real check is the score difference. The speed condition (3x) holds for cold
runs and for permutation tests but **not for a warm full run versus a warm fast run** (1.6x), because the remaining cost
(loading the cached arrays, the logistic-regression fits, projecting the validation rows) is similar in both modes (not profiled further). For the permutation test: run it once with real
labels (or the first permutation) to fill the labels-free cache, then each permutation takes about 1-2 minutes. For learning
curves each fraction uses different rows, so each is cold: about 5 fits instead of 25.

## 9. Switches available to A

```python
from src import ensemble
ensemble.final_specs(use_weights=True, threshold='nested', use_connectome=True, use_chain=True, use_ensemble=True)
ensemble.final_blocks(...)            # blocks to load (meta_clean, edges_raw; meta_clean only if use_connectome=False)
out = ensemble.run_final('NAME', folds=None, train_fraction=1.0, labels=None, save=True, fast=False, ...)
model = ensemble.fit_final(...)       # fitted on all train-dev children; never loads held-out children
model.predict(X)                      # DataFrame p_adhd, p_sex, pred_adhd, pred_sex for a combined feature frame
```

* `use_weights=False`: no sample weights in fitting (thresholds are still tuned with the metric weights).
* `threshold`: 'fixed' (0.5/0.5), 'nested' (default) or 'joint'.
* `use_connectome=False`: Sex = `best_meta_sex_spec` (metadata only); ADHD is unaffected (already metadata only).
* `use_chain` and `use_ensemble`: the frozen model has neither, so both fall back to the single models and print one line
  ("use_chain=True but the final configuration has no chain: ignored"). `ensemble.FINAL_CHOICE` states the frozen
  configuration; the chain, voting and fused code paths remain available if the choice is changed.
* `run_final`: `folds` any Series of fold ids (repeated CV, leave-one-site-out), `train_fraction` stratified subsample of
  each training split (validation rows untouched), `labels=(y_adhd, y_sex)` replaces the labels for fitting, thresholds AND
  scoring (permutation tests), `X` a pre-loaded train-dev frame, `fast=True` as in section 8. Returns
  `{{'folds', 'oof', 'row', 'mean', 'sd', 'seconds', 'peak_mb', 'notes'}}`; `save=False` writes nothing.
* Set `C_CACHE_DIR` under `~/.cache` before any tangent-space run (never /tmp, never inside the repo).

## 10. Reductions, deviations and problems

* **Environment**: `pyriemann` was not installed in the Anaconda Python that has to be used (the repo venv is blocked by
  Windows Application Control and has pandas 3). I installed `pyriemann==0.12` (the venv's version) with `--no-deps`, plus its
  two missing dependencies `array_api_compat` and `array_api_extra`. As in Phase 1, rows are therefore not guaranteed
  bit-identical to rows run in another environment (see section 3: ADHD 0.885 here against 0.887 in A's E21).
* **Cache warm-up**: a cold tangent fit takes minutes here, so the cache was filled by four independent Python processes
  (`experiments/B/P2_warm_cache.py`, same code path and keys as the real runs, thread settings untouched), then the rows ran
  warm. The numbers are the same function outputs.
* **E19-sex-late** is an extra row (see section 2). **E20-early / E20-late** were not created (C's).
* Approximation in the chain's ADHD threshold (section 3). Platt calibrator is fitted unweighted on the OOF probabilities;
  a non-positive slope falls back to the identity.
* The ET `n_estimators=300` etc. come from `best_adhd_spec` unchanged. E24-full members other than ExtraTrees use zoo defaults.
* The first E19 launch was stopped before any fold finished because the working tree was dirty; all saved rows record a clean
  tree (`git.dirty = false`).
* Full `pytest`: 188 passed, 4 skipped, 3 failed for reasons unrelated to this branch: `tests/test_split.py::test_saved_split_matches_real_labels` needs the raw `TRAINING_SOLUTIONS.xlsx` (not on this machine) and the two `F7_Boruta` tests need the `boruta` package (not installed in this Python). I did not install it.
* Tests: `tests/test_ensemble_final.py` (fold safety of every fit for chain/no chain, fixed/nested/joint thresholds and fast
  mode; chain column is the calibrated OOF probability; `fit_final.predict`; `run_final` options).
"""
    (RESULTS_DIR / "B_phase2_freeze.md").write_text(md, encoding="utf-8")
    print(md[:600])


if __name__ == "__main__":
    main()
