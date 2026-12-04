"""[A] Project metric and per-group report.

Project score = mean of two weighted F1 scores (positive class), one for ADHD_Outcome and one for
Sex_F. Every child gets weight 2 if ADHD_Outcome = 1 and Sex_F = 1 (female ADHD), otherwise 1,
and the same weights are used for both targets (technique H2: sample_weights).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

FEMALE_ADHD_WEIGHT = 2.0


def sample_weights(y_adhd, y_sex, weight: float = FEMALE_ADHD_WEIGHT) -> np.ndarray:
    """Weight 2 for female-ADHD children (ADHD=1 and Sex_F=1), 1 for everyone else."""
    a = np.asarray(y_adhd, dtype=int)
    s = np.asarray(y_sex, dtype=int)
    return np.where((a == 1) & (s == 1), weight, 1.0)


def _to_labels(p, threshold: float) -> np.ndarray:
    """Probabilities -> 0/1 labels (labels that are already 0/1 are unchanged at threshold 0.5)."""
    return (np.asarray(p, dtype=float) >= threshold).astype(int)


def weighted_f1(y_true, y_pred, weights) -> float:
    """Binary F1 of the positive class with per-sample weights."""
    return float(f1_score(y_true, y_pred, sample_weight=weights, zero_division=0))


def score_components(y_adhd, y_sex, p_adhd, p_sex, t_adhd: float = 0.5,
                     t_sex: float = 0.5) -> dict:
    """Return {'f1_adhd', 'f1_sex', 'score'} for probabilities or 0/1 predictions."""
    w = sample_weights(y_adhd, y_sex)
    f_a = weighted_f1(y_adhd, _to_labels(p_adhd, t_adhd), w)
    f_s = weighted_f1(y_sex, _to_labels(p_sex, t_sex), w)
    return {"f1_adhd": f_a, "f1_sex": f_s, "score": (f_a + f_s) / 2}


def project_score(y_adhd, y_sex, p_adhd, p_sex, t_adhd: float = 0.5, t_sex: float = 0.5) -> float:
    """Mean of the weighted F1 for ADHD and for Sex_F (female-ADHD children weighted 2x).

    p_adhd / p_sex can be probabilities (thresholded at t_adhd / t_sex) or 0/1 predictions.
    """
    return score_components(y_adhd, y_sex, p_adhd, p_sex, t_adhd, t_sex)["score"]


def per_group_report(y_adhd, y_sex, pred_adhd, threshold: float = 0.5) -> pd.DataFrame:
    """ADHD precision, recall and F1 within each of the 4 groups.

    Groups: female-ADHD, male-ADHD, female-control, male-control. Inside a control group there
    are no true positives, so recall/F1 are undefined (NaN) and precision is 0 if anything is
    predicted positive; ``pred_pos_rate`` and ``accuracy`` are informative for every group.
    """
    a = np.asarray(y_adhd, dtype=int)
    s = np.asarray(y_sex, dtype=int)
    p = _to_labels(pred_adhd, threshold)
    groups = {"female-ADHD": (a == 1) & (s == 1), "male-ADHD": (a == 1) & (s == 0),
              "female-control": (a == 0) & (s == 1), "male-control": (a == 0) & (s == 0)}
    rows = []
    for name, m in groups.items():
        if m.sum() == 0:
            rows.append((name, 0, np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        has_pos = a[m].sum() > 0
        rows.append((
            name, int(m.sum()),
            precision_score(a[m], p[m], zero_division=0) if p[m].sum() else np.nan,
            recall_score(a[m], p[m], zero_division=0) if has_pos else np.nan,
            f1_score(a[m], p[m], zero_division=0) if has_pos else np.nan,
            accuracy_score(a[m], p[m]), p[m].mean()))
    return pd.DataFrame(rows, columns=["group", "n", "precision", "recall", "f1", "accuracy",
                                       "pred_pos_rate"]).set_index("group")
