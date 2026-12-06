"""Phase 2b stage 5 (A7 on the final model): label-permutation test, fast mode, via analysis.permutation_test.

50 permutations of the (ADHD, Sex_F) label pair (25 if the full FINAL run of stage 1 took more than 300 s).
Same folds, 2x weights and nested thresholds as FINAL. The observed score is computed in fast mode as well (same
outer probabilities as the full mode, thresholds from the shared inner pass), so it can differ slightly from FINAL.
Checkpoint after every permutation (results/A_phase2b_permutation_ckpt.json). Writes, last,
results/A_phase2b_permutation.csv.
"""
import pandas as pd

from experiments.A import final_tools as ft

STAGE = "05 permutation test"


def main():
    ft.setup()
    marker = ft.out("permutation.csv")
    if ft.skip_if_done(marker, STAGE):
        return
    from src.analysis import permutation_test
    n_perm = ft.N_PERM // 2 if ft.slow_machine() else ft.N_PERM
    print(f"[{STAGE}] n_perm = {n_perm}", flush=True)
    X, ya, ys, folds = ft.load_data()
    timer = ft.Timer()
    r = permutation_test(None, None, n_perm=n_perm, data=(X, ya, ys, folds), cv_fn=ft.final_cv_fn(fast=True),
                         checkpoint=ft.out("permutation_ckpt.json"), verbose=True)
    rows = [{"model": "FINAL (frozen)", "mode": "fast", "sample_weight": "2x", "threshold": "nested",
             "n_perm": n_perm, "metric": m, "observed": r["observed"][m], "null_mean": r["null_mean"][m],
             "null_sd": r["null_sd"][m], "null_max": r["null_max"][m], "p_value": r["p_value"][m],
             "min_possible_p": 1 / (n_perm + 1), "seconds_total": timer.seconds}
            for m in ("f1_adhd", "f1_sex", "score")]
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False), flush=True)
    df.to_csv(marker, index=False)


if __name__ == "__main__":
    main()
