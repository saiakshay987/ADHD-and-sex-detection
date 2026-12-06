"""Step 4: measure run_final(fast=True) against the full FINAL run (B phase 2).

    python -m experiments.B.FREEZE_fast

Needs the saved FINAL row/OOF (FREEZE_final). Runs run_final(fast=True, save=False) on the real labels and on
permuted labels, and compares with the full run: wall-clock, project score (within one fold SD of FINAL?) and the
Pearson correlation of the pooled out-of-fold probabilities (above 0.98?). Writes results/B_phase2_fast.json.
Cold = the cache holds no fit of the labels-free preprocessing yet; warm = it does (every later permutation).
"""
from __future__ import annotations

import json
import time

import numpy as np

from src import ensemble, features, results
from src.config import RESULTS_DIR, SEED


def compare(fast, full_row, full_oof):
    f = fast["oof"].set_index("participant_id").loc[full_oof.index]
    return {"score_fast": fast["mean"]["score"], "score_full": full_row["mean"]["score"],
            "score_diff": fast["mean"]["score"] - full_row["mean"]["score"], "full_score_sd": full_row["sd"]["score"],
            "f1_adhd_fast": fast["mean"]["f1_adhd"], "f1_sex_fast": fast["mean"]["f1_sex"],
            "corr_p_adhd": float(np.corrcoef(f["p_adhd"], full_oof["p_adhd"])[0, 1]),
            "corr_p_sex": float(np.corrcoef(f["p_sex"], full_oof["p_sex"])[0, 1]),
            "seconds": fast["seconds"], "peak_mb": fast["peak_mb"]}


def main():
    full_row = results.load_rows([ensemble.FINAL_EXP_ID])[0]
    full_oof = results.load_oof(ensemble.FINAL_EXP_ID)
    out = {"full_seconds": full_row["settings"]["elapsed_seconds"]}
    for name, labels in (("fast_real_labels", None), ("fast_real_labels_again", None), ("fast_permuted_labels", "perm")):
        lab = None
        if labels:
            X_ids = full_oof.index
            ya, ys = features.get_labels(X_ids)
            perm = np.random.default_rng(SEED).permutation(len(X_ids))
            lab = (ya.to_numpy()[perm], ys.to_numpy()[perm])
        t0 = time.time()
        r = ensemble.run_final(f"FINAL-{name}", save=False, fast=True, labels=lab, verbose=False)
        out[name] = {**compare(r, full_row, full_oof), "wall_seconds": time.time() - t0}
        print(name, json.dumps(out[name]), flush=True)
    (RESULTS_DIR / "B_phase2_fast.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
