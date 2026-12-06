# Person C, Phase 2 summary: early versus late fusion

All rows: 5-fold CV on the 970 train-dev children (shared folds), mean ± sample SD over folds, F1 weighted 2x for female-ADHD children, `sample_weight='2x'`, `threshold='nested'`, owner C. The held-out set was never loaded.

## 1. Table 1 rows (Phase 2)

| Model | ADHD F1 (weighted) | Sex F1 (weighted) | Project score (mean of the two) | ADHD accuracy | Sex accuracy |
|---|---|---|---|---|---|
| E20-late: Late fusion, both targets: StackingClassifier(cv=5, LR) over B's metadata model (best_adhd_spec / best_meta_sex_spec) and best_connectome_spec(target); reduction: tangent reference mean fitted once per stack fit and shared by the 5 stacking folds; members calibrated with isotonic regression (cv=3, final step) | 0.886 ± 0.013 | 0.752 ± 0.025 | 0.819 ± 0.015 | 0.786 | 0.737 |
| E20-late-sex: Late fusion for sex only (stack of best_meta_sex_spec and best_connectome_spec('sex')); ADHD = B's best_adhd_spec; reduction: tangent reference mean fitted once per stack fit and shared by the 5 stacking folds; members calibrated with isotonic regression (cv=3, final step) | 0.885 ± 0.011 | 0.752 ± 0.025 | 0.818 ± 0.015 | 0.780 | 0.737 |
| E20-early: Early fusion, both targets: one model on metadata + tangent-space connectome (a=0.2, LR C=0.01) for ADHD (conn_spec) and best_sex_spec() for sex | 0.848 ± 0.006 | 0.747 ± 0.021 | 0.797 ± 0.009 | 0.687 | 0.753 |
| C-best-sex-recmeta: best_sex_spec with A's recommended metadata preprocessing (lr: median, one-hot, standard, site columns dropped) + tangent a=0.2 -> LR C=0.01 | 0.874 ± 0.007 | 0.747 ± 0.021 | 0.810 ± 0.012 | 0.774 | 0.753 |

Reference rows (Phase 1, owners B and C):

| Model | ADHD F1 (weighted) | Sex F1 (weighted) | Project score (mean of the two) | ADHD accuracy | Sex accuracy |
|---|---|---|---|---|---|
| E14-best-lr-C0.01: Sex: metadata + tangent space (shrinkage 0.2) -> logistic regression C=0.01 (fixed C, a separate row, not tuned on validation folds) | 0.874 ± 0.007 | 0.747 ± 0.021 | 0.810 ± 0.012 | 0.774 | 0.753 |
| E23-et: Optuna-tuned et on metadata, both targets (nested: 30 trials, inner 3-fold) | 0.883 ± 0.009 | 0.638 ± 0.004 | 0.760 ± 0.004 | 0.779 | 0.375 |
| E22-lr_en: Model zoo: lr_en on metadata, both targets (2x weights, nested threshold) | 0.881 ± 0.010 | 0.637 ± 0.012 | 0.759 ± 0.006 | 0.784 | 0.403 |
| CONN-tangent-sex: Sex connectome only: tangent -> lr {"shrinkage": 0.2, "C": 0.01} (config of E14-best-lr-C0.01), no metadata | 0.874 ± 0.007 | 0.742 ± 0.028 | 0.808 ± 0.015 | 0.774 | 0.745 |
| CONN-tangent-adhd: ADHD connectome only: tangent -> lr {"shrinkage": 0.2, "C": 0.01} (config of E14-best-lr-C0.01), no metadata | 0.850 ± 0.002 | 0.561 ± 0.047 | 0.706 ± 0.023 | 0.686 | 0.533 |

## 2. Early versus late fusion: verdict

**Late fusion wins for ADHD and ties for sex; use it.**

* **ADHD: late fusion is clearly better than early fusion.** E20-late 0.886 Â± 0.013 against E20-early
  0.848 Â± 0.006 (+0.038, about 3 fold SDs). Early fusion puts about 45 metadata columns next to about
  20,000 tangent-space columns in one logistic regression with C=0.01, so the SDQ signal is swamped. Its
  pooled ADHD AUC falls to 0.649 and its accuracy (0.687) equals the ADHD rate: it labels almost every child
  ADHD. Stacking keeps B's metadata model intact. ADHD AUC is 0.838, and its F1 equals B's
  metadata-only E23-et (0.883 Â± 0.009) within noise. So the connectome adds no ADHD signal, but late fusion
  no longer loses the signal that the metadata carries.
* **Sex: late fusion is level with early fusion.** E20-late Sex F1 0.752 Â± 0.025 against best_sex_spec()
  (E14-best-lr-C0.01 / E20-early) 0.747 Â± 0.021: +0.005, well under one fold SD. Pooled sex AUC is
  0.843 against 0.838. The metadata adds very little sex signal (B's best metadata model, E22-lr_en, has
  AUC 0.640), so the stack leans on the connectome member, as it did in the smoke test (meta-learner
  coefficients about 1.4 for metadata and 2.6 for connectome).
* **E20-late-sex** (B's best_adhd_spec for ADHD, late fusion for sex): ADHD 0.885 Â± 0.011, Sex
  0.752 Â± 0.025, project score 0.818 Â± 0.015. Its sex predictions match E20-late's, as they should: same
  spec, same folds and seeds.
* **Project score:** E20-late reaches 0.819 Â± 0.015, the highest C row so far (best_sex_spec with the
  reference ADHD model: 0.810 Â± 0.012; B's two specs together: about 0.761). The gain over 0.810 is under
  one SD.

## 3. Recommended-metadata refresh (C-best-sex-recmeta)

best_sex_spec() with its metadata branch rebuilt from A's `preprocessing.recommended_meta_spec('sex', 'lr')`
(median, one-hot, standard scaling, site columns dropped) gives 0.747 Â± 0.021, identical to
E14-best-lr-C0.01. The refresh is applied: 9 site dummies are dropped and out-of-fold probabilities
change by up to 0.007. But no prediction changes, because the metadata branch is negligible next to the
connectome at C=0.01. **Not kept.** The option stays available as `conn_spec(..., meta='recommended')`.

## 4. What changed in the hand-off functions (src/models_sex.py)

* **`best_sex_spec()` and `BEST_SEX_EXP_ID` are unchanged** (E14-best-lr-C0.01). Neither late fusion
  (+0.005) nor the refresh (+0.000) beats it by more than one fold SD, **so B's chain needs no change**.
  A10 and A11 were not rerun.
* **New: `late_fusion_spec(target, calibration='isotonic')`.** It stacks B's metadata model with
  best_connectome_spec(target): StackingClassifier with a LogisticRegression(random_state=SEED)
  meta-learner, cv=StratifiedKFold(5, shuffle, SEED), stack_method='predict_proba'. Both members are
  calibrated on their final step with isotonic regression (cv=3), via A's calibration helpers. The
  2x weights reach both members and the meta-learner. `LATE_FUSION_EXP_ID = "E20-late"`.
  **Note for A:** this replaces the probability-averaging `late_fusion_spec` merged earlier for the
  modality ablation (E21-late). That version is still available unchanged as `average_fusion_spec(target,
  weight=0.5, meta=None, conn=None)`. E21-late should call whichever of the two the ablation intends.
* **New option: `conn_spec(..., meta='recommended')`.** It uses A's recommended metadata preprocessing
  inside the joint model. The default ('default') leaves every existing spec and name unchanged.
* `best_connectome_spec(target)` is unchanged.

## 5. Reductions and deviations

* **Shared tangent reference inside the stack.** In late_fusion_spec the tangent-space reference mean is
  fitted once per fit, on the rows given to fit(), and shared by the 5 stacking folds; it is not refitted
  inside every stacking fold. The step is unsupervised, and the outer validation and nested-threshold
  validation children are never seen. The only effect is slightly optimistic level-1 inputs for the
  meta-learner. Without this, each outer fold needs about 30 tangent fits (5 stacking folds plus a full fit,
  times 5 for the outer fit and the 4 nested-threshold fits). This is recorded in the E20-late and
  E20-late-sex row descriptions.
* **Runtime.** E20-late took about 30 min and E20-late-sex about 21 min (with 4 to 8 min per fold),
  around the 30-minute guideline. The first E20-late run was stopped after about 95 min because of a
  quadratic column split in `TangentColumns`. That bug was fixed before the saved run; the fix changes
  only speed, not results.
* **ADHD early-fusion row.** Phase 1 had no metadata-plus-connectome ADHD model, so E20-early uses the
  best sex representation for ADHD too: conn_spec('adhd', 'tangent', 'lr', with_meta=True,
  shrinkage=0.2, C=0.01).
* **Model pairing.** E20-late-sex pairs the sex model with B's best_adhd_spec(), not reference_meta_spec('adhd'),
  as the Phase 2 plan asked. C-best-sex-recmeta uses reference_meta_spec('adhd'), so it is directly comparable
  with E14-best-lr-C0.01.
* **Pickling.** The fitted late-fusion pipeline cannot be pickled, because of a local function inside
  make_meta_pipeline. This is the same as best_sex_spec(), and run_cv does not need it.
