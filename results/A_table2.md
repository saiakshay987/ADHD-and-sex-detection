# Table 2: held-out score of the frozen final model

Single scoring of the 243 held-out children with the model fitted on the 970 train-dev children (`results/FINAL_CONFIG.json`; thresholds ADHD 0.50, Sex 0.22). Project score = mean of the positive-class F1 for ADHD and Sex_F, female-ADHD children weigh 2. CI = 95% percentile bootstrap of the children (1000 resamples, seed 42).

| Row | Project score | 95% CI | ADHD F1 | Sex F1 | n |
|---|---|---|---|---|---|
| FINAL, held-out | **0.808** | [0.763, 0.848] | 0.896 | 0.720 | 243 |
| FINAL, cross-validated (5 folds, mean ± SD) | 0.816 ± 0.014 | | 0.885 ± 0.011 | 0.747 ± 0.021 | 970 |
| All-positive baseline, held-out | 0.738 | | 0.851 | 0.624 | 243 |
| All-positive baseline, cross-validated (E02-allpos) | 0.738 ± 0.001 | | 0.850 ± 0.001 | 0.626 ± 0.002 | 970 |

Held-out composition: 167 ADHD, 83 female, 50 female-ADHD children.
Bootstrap CI of the female-ADHD recall: 0.980 [0.933, 1.000].
