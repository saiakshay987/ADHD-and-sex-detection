"""Phase 2b stage 1: reproduce the FINAL row on this machine (full mode, nothing saved to results/rows).

Compares per fold with results/rows/FINAL.json (B's row) and with results/oof/FINAL.csv (probabilities).
Writes results/A_phase2b_final_check_folds.csv (per fold: reference, this run, difference) and, last,
results/A_phase2b_final_check.json (means, SDs, wall time, peak memory, probability differences).
"""
import json

import numpy as np
import pandas as pd

from experiments.A import final_tools as ft

STAGE = "01 FINAL reproduction"
COLS = ["f1_adhd", "f1_sex", "score", "t_adhd", "t_sex"]


def main():
    ft.setup()
    marker = ft.out("final_check.json")
    if ft.skip_if_done(marker, STAGE):
        return
    from src import results
    from src.ensemble import run_final
    r = run_final("FINAL-A-check", save=False, fast=False, verbose=True)
    mine = pd.DataFrame(r["folds"]).sort_values("fold").reset_index(drop=True)
    ref_row = results.load_rows(["FINAL"])[0]
    ref = pd.DataFrame(ref_row["folds"]).sort_values("fold").reset_index(drop=True)
    tab = pd.DataFrame({"fold": mine["fold"]})
    for c in COLS:
        tab[f"{c}_B"], tab[f"{c}_this_machine"] = ref[c], mine[c]
        tab[f"{c}_diff"] = mine[c] - ref[c]
    tab.to_csv(ft.out("final_check_folds.csv"), index=False)
    mine.to_csv(ft.out("final_check_fold_metrics.csv"), index=False)
    oof_ref = results.load_oof("FINAL").sort_index()
    oof_me = r["oof"].set_index("participant_id").sort_index()
    dp = {c: float(np.abs(oof_me[c].to_numpy() - oof_ref[c].to_numpy()).max()) for c in ("p_adhd", "p_sex")}
    npred = {c: int((oof_me[c].to_numpy() != oof_ref[c].to_numpy()).sum()) for c in ("pred_adhd", "pred_sex")}
    summary = {"seconds": r["seconds"], "peak_mb": r["peak_mb"],
               "mean_this_machine": r["mean"], "sd_this_machine": r["sd"],
               "mean_B": ref_row["mean"], "sd_B": ref_row["sd"],
               "max_abs_diff_fold_metric": {c: float(tab[f"{c}_diff"].abs().max()) for c in COLS},
               "max_abs_diff_oof_probability": dp, "n_oof_predictions_that_differ": npred,
               "slower_than_300s": bool(r["seconds"] > ft.SLOW_SECONDS)}
    print(tab.round(4).to_string(index=False))
    print(json.dumps(summary, indent=1), flush=True)
    marker.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
