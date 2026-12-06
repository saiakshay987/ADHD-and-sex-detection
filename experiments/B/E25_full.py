"""E25-full: out-of-fold stacking over the members of E24-full (B phase 2b, Step 4; run last).

Members as E24-full: ADHD = lr_l2, tuned et (best_adhd_spec), catboost; Sex = best_sex_spec + metadata lr_en. Instead of an
equal-weight vote: StackFinalModel = per stack fit, StratifiedKFold(4) out-of-fold probabilities of the sigmoid-calibrated
members (CalibratedClassifierCV, cv=3), LogisticRegression meta-learner with the 2x weights; members then refitted on all
rows. Same folds, 2x weights, inner folds and nested thresholds as every other row.
Reduction (stated in the row description): each member's preprocessing, including the tangent-space reference mean, is fitted
once per outer fold without labels (the cached fit of FINAL's fast mode), and the stack, calibration and inner folds only refit
the final models. Without it, stacking needs 25 cold tangent fits per outer fold.

    C_CACHE_DIR=~/.cache/b_phase2_tangent python -m experiments.B.E25_full
"""
from __future__ import annotations

import warnings

from src import ensemble, results

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

DESC = ("Stacking over the E24-full members: ADHD = lr_l2, tuned et, catboost; Sex = best_sex_spec + metadata lr_en; "
        "StratifiedKFold(4) out-of-fold stack, sigmoid-calibrated members (cv=3), LogisticRegression meta-learner, 2x, nested. "
        "Reduction: each member's (unsupervised) preprocessing incl. the tangent reference mean fitted once per outer fold")

if __name__ == "__main__":
    if results.row_path("E25-full").exists():
        print("[E25-full] row exists, skipping")
    else:
        r = ensemble.stack_cv("E25-full", DESC)
        m, s = r["mean"], r["sd"]
        print(f"E25-full  ADHD F1 {m['f1_adhd']:.3f} ± {s['f1_adhd']:.3f} | Sex F1 {m['f1_sex']:.3f} ± {s['f1_sex']:.3f} | "
              f"score {m['score']:.3f} ± {s['score']:.3f}   {r['settings']['elapsed_seconds']:.0f} s")
