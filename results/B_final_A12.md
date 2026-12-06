# A12 on FINAL: missed vs caught female-ADHD children

Row analysed: `FINAL` (out-of-fold predictions, 5 folds, train-dev children only).
Female-ADHD children: 200; caught (predicted ADHD): 195; missed: 5.

Means (Mann-Whitney p-values are exploratory and uncorrected and rest on 5 missed children, so differences are descriptive):

| variable                   |   caught_mean |   caught_n |   missed_mean |   missed_n |   diff_missed_minus_caught |   mannwhitney_p |
|:---------------------------|--------------:|-----------:|--------------:|-----------:|---------------------------:|----------------:|
| MRI_Track_Age_at_Scan      |        11.26  |        136 |          12.1 |          3 |                      0.84  |           0.822 |
| SDQ_SDQ_Hyperactivity      |         6.321 |        193 |           1.4 |          5 |                     -4.921 |           0     |
| SDQ_SDQ_Conduct_Problems   |         2.326 |        193 |           0.4 |          5 |                     -1.926 |           0.018 |
| SDQ_SDQ_Emotional_Problems |         3.124 |        193 |           1.2 |          5 |                     -1.924 |           0.062 |
| SDQ_SDQ_Peer_Problems      |         2.575 |        193 |           1.6 |          5 |                     -0.975 |           0.37  |
| SDQ_SDQ_Prosocial          |         7.87  |        193 |           8   |          5 |                      0.13  |           0.355 |
| SDQ_SDQ_Difficulties_Total |        14.347 |        193 |           4.6 |          5 |                     -9.747 |           0     |
| SDQ_SDQ_Generating_Impact  |         5.093 |        193 |           1.8 |          5 |                     -3.293 |           0.004 |
| n_missing                  |         0.928 |        195 |           0.4 |          5 |                     -0.528 |           0.43  |

Missingness:

| variable                               |   caught |   missed |
|:---------------------------------------|---------:|---------:|
| MRI_Track_Age_at_Scan missing (share)  |    0.303 |      0.4 |
| Barratt_Barratt_P2_Edu missing (share) |    0.179 |      0   |
| SDQ_SDQ_Hyperactivity missing (share)  |    0.01  |      0   |

Site / period counts:

`Basic_Demos_Enroll_Year`

|   Basic_Demos_Enroll_Year |   caught |   missed |
|--------------------------:|---------:|---------:|
|                      2015 |        4 |        0 |
|                      2016 |       21 |        0 |
|                      2017 |       41 |        2 |
|                      2018 |       76 |        2 |
|                      2019 |       52 |        1 |
|                      2020 |        1 |        0 |

`Basic_Demos_Study_Site`

|   Basic_Demos_Study_Site |   caught |   missed |
|-------------------------:|---------:|---------:|
|                        1 |      103 |        3 |
|                        2 |        3 |        0 |
|                        3 |       67 |        1 |
|                        4 |       22 |        1 |

`MRI_Track_Scan_Location`

|   MRI_Track_Scan_Location |   caught |   missed |
|--------------------------:|---------:|---------:|
|                         1 |       19 |        0 |
|                         2 |       87 |        2 |
|                         3 |       85 |        3 |
|                         4 |        4 |        0 |

Figures: `outputs/figures/B/final_A12_missed_vs_caught.png`, `outputs/figures/B/final_A12_site_counts.png`.
