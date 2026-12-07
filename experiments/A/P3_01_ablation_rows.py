"""Brief fixes, step 1: the three one-at-a-time ablations of the final model as saved Table 1 rows.

    python -m experiments.A.P3_01_ablation_rows

Same calls as experiments/A/P2B_03_ablation.py (full mode, nothing else changed), but with save=True so that
results/rows/<exp_id>.json and results/oof/<exp_id>.csv exist:

  FINAL-noweights      use_weights=False   (nested thresholds still tuned with the metric weights)
  FINAL-fixedthr       threshold='fixed'   (0.5 for both targets)
  FINAL-noconnectome   use_connectome=False (Sex uses the metadata-only model of the final specs)

Each row is compared with the per-fold numbers saved in results/A_phase2b_ablation_<variant>.csv. Only the 970 train-dev
children and the shared folds are used; no held-out child is loaded. Existing rows are never overwritten.
"""
import pandas as pd

from experiments.A import final_tools as ft

VARIANTS = {
    "FINAL-noweights": ("no-weights", dict(use_weights=False),
                        "Ablation of FINAL: no 2x female-ADHD sample weights (use_weights=False); everything else as FINAL, nested thresholds"),
    "FINAL-fixedthr": ("fixed-threshold", dict(threshold="fixed"),
                       "Ablation of FINAL: fixed 0.5 thresholds for both targets instead of nested tuning; everything else as FINAL"),
    "FINAL-noconnectome": ("no-connectome", dict(use_connectome=False),
                           "Ablation of FINAL: no connectome (use_connectome=False), Sex from the metadata-only model; everything else as FINAL"),
}


def main():
    ft.setup()
    ft.check_disk()
    from src import results
    from src.ensemble import run_final
    for exp_id, (variant, kw, desc) in VARIANTS.items():
        if results.row_path(exp_id).exists():
            print(f"[{exp_id}] row exists, skipping", flush=True)
            continue
        print(f"[{exp_id}] {variant}", flush=True)
        r = run_final(exp_id, save=True, fast=False, verbose=False, description=desc, **kw)
        ref = pd.read_csv(ft.out(f"ablation_{variant}.csv"))
        mine = pd.DataFrame(r["folds"])
        cols = ["f1_adhd", "f1_sex", "score", "acc_adhd", "acc_sex", "t_adhd", "t_sex"]
        diff = float((mine[cols].to_numpy() - ref[cols].to_numpy()).__abs__().max())
        print(f"[{exp_id}] mean score {r['mean']['score']:.4f} (ADHD F1 {r['mean']['f1_adhd']:.4f}, Sex F1 {r['mean']['f1_sex']:.4f}); "
              f"max abs difference to results/A_phase2b_ablation_{variant}.csv over {cols}: {diff:.2e}; {r['seconds']:.0f} s", flush=True)
        assert diff < 1e-9, "row differs from the saved ablation numbers"


if __name__ == "__main__":
    main()
