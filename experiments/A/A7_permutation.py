"""A7: label-permutation test (n_perm=100) on the train-dev folds -> results/A_permutation_phase1.csv.

Runs, in this order: the E03 spec under the E03 row's own settings (fixed 0.5 thresholds, no weights),
the E03 spec under the P1 settings (2x weights, nested thresholds), and the best meta spec so far
(highest mean project score among the A rows with P1 settings) under the P1 settings.
"""
import sys
import time

import pandas as pd

from experiments.A.common import best_row, best_specs, meta_row  # noqa: F401
from src.analysis import permutation_test
from src.config import RESULTS_DIR
from src.preprocessing import meta_spec

N_PERM = 100
OUT = RESULTS_DIR / "A_permutation_phase1.csv"


def run(label, ref, specs, sample_weight, threshold, rows):
    t0 = time.time()
    r = permutation_test(*specs, n_perm=N_PERM, sample_weight=sample_weight, threshold=threshold,
                         verbose=True)
    for m in ("f1_adhd", "f1_sex", "score"):
        rows.append({"model": label, "reference_row": ref, "sample_weight": sample_weight,
                     "threshold": threshold, "n_perm": N_PERM, "metric": m,
                     "observed": r["observed"][m], "null_mean": r["null_mean"][m],
                     "null_sd": r["null_sd"][m], "null_max": r["null_max"][m], "p_value": r["p_value"][m]})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"{label}: p(score)={r['p_value']['score']:.3f}  observed {r['observed']['score']:.3f} vs null "
          f"{r['null_mean']['score']:.3f} +/- {r['null_sd']['score']:.3f}  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    rows = []
    e03 = (meta_spec("adhd", "lr"), meta_spec("sex", "lr"))
    run("E03 spec (LR median/one-hot/standard)", "E03", e03, "none", "fixed", rows)
    run("E03 spec (LR median/one-hot/standard)", "E17-lr-median", e03, "2x", "nested", rows)
    best = best_row()
    print("best meta spec so far:", best["exp_id"], round(best["mean"]["score"], 3), flush=True)
    run(f"best meta spec ({best['exp_id']}: {best['specs']['adhd']['name']})", best["exp_id"],
        best_specs(best), "2x", "nested", rows)
