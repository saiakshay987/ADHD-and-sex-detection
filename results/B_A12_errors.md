# A12 error analysis: missed vs caught female-ADHD children

Row analysed: `E23-et` (best single-family row so far by ADHD F1), out-of-fold predictions of all 5 folds.
Female-ADHD children: 200; caught (predicted ADHD): 193; missed: 7.

Means (Mann-Whitney U p-values are exploratory, uncorrected, and rest on only 7 missed children, so differences are descriptive):

| variable                   |   caught_mean |   caught_n |   missed_mean |   missed_n |   diff_missed_minus_caught |   mannwhitney_p |
|:---------------------------|--------------:|-----------:|--------------:|-----------:|---------------------------:|----------------:|
| MRI_Track_Age_at_Scan      |        11.287 |        134 |        11.045 |          5 |                     -0.242 |           0.721 |
| SDQ_SDQ_Hyperactivity      |         6.339 |        192 |         1.667 |          6 |                     -4.672 |           0     |
| SDQ_SDQ_Conduct_Problems   |         2.339 |        192 |         0.333 |          6 |                     -2.005 |           0.007 |
| SDQ_SDQ_Emotional_Problems |         3.13  |        192 |         1.333 |          6 |                     -1.797 |           0.062 |
| SDQ_SDQ_Peer_Problems      |         2.573 |        192 |         1.833 |          6 |                     -0.74  |           0.526 |
| SDQ_SDQ_Prosocial          |         7.859 |        192 |         8.333 |          6 |                      0.474 |           0.165 |
| SDQ_SDQ_Difficulties_Total |        14.38  |        192 |         5.167 |          6 |                     -9.214 |           0     |
| SDQ_SDQ_Generating_Impact  |         5.109 |        192 |         1.833 |          6 |                     -3.276 |           0.002 |
| n_missing                  |         0.876 |        193 |         2     |          7 |                      1.124 |           0.596 |

Missingness:

| variable                               |   caught |   missed |
|:---------------------------------------|---------:|---------:|
| MRI_Track_Age_at_Scan missing (share)  |    0.306 |    0.286 |
| Barratt_Barratt_P2_Edu missing (share) |    0.176 |    0.143 |
| SDQ_SDQ_Hyperactivity missing (share)  |    0.005 |    0.143 |

Site / period counts:

`Basic_Demos_Enroll_Year`

|   Basic_Demos_Enroll_Year |   caught |   missed |
|--------------------------:|---------:|---------:|
|                      2015 |        3 |        1 |
|                      2016 |       20 |        1 |
|                      2017 |       41 |        2 |
|                      2018 |       76 |        2 |
|                      2019 |       52 |        1 |
|                      2020 |        1 |        0 |

`Basic_Demos_Study_Site`

|   Basic_Demos_Study_Site |   caught |   missed |
|-------------------------:|---------:|---------:|
|                        1 |      101 |        5 |
|                        2 |        3 |        0 |
|                        3 |       67 |        1 |
|                        4 |       22 |        1 |

`MRI_Track_Scan_Location`

|   MRI_Track_Scan_Location |   caught |   missed |
|--------------------------:|---------:|---------:|
|                         1 |       17 |        2 |
|                         2 |       87 |        2 |
|                         3 |       85 |        3 |
|                         4 |        4 |        0 |

Figures: `outputs/figures/B/A12_missed_vs_caught.png`, `outputs/figures/B/A12_site_counts.png`.
