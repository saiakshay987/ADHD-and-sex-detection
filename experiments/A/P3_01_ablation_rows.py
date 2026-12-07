"""Brief fixes, step 1: the three one-at-a-time ablations of the final model as saved Table 1 rows.

    python -m experiments.A.P3_01_ablation_rows

Same calls as experiments/A/P2B_03_ablation.py (full mode, nothing else changed), but with save=True so that
results/rows/<exp_id>.json and results/oof/<exp_id>.csv exist:

  FINAL-noweights      use_weights=False   (nested thresholds still tuned with the metric weights)
  FINAL-fixedthr       threshold='fixed'   (0.5 for both targets)

  no-connectome        use_connectome=False: NOT saved again. The run is identical to the existing row E21-meta (every fold metric and
                       every out-of-fold probability, to 1e-15), so E21-meta is the no-connectome ablation row; this script
                       re-runs the variant without saving (about 20 s) and asserts the equality.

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
}
REUSED = {"no-connectome": ("E21-meta", dict(use_connectome=False))}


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
    for variant, (row_id, kw) in REUSED.items():
        r = run_final(f"FINAL-A-abl-{variant}", save=False, fast=False, verbose=False, **kw)
        old = results.load_rows([row_id])[0]
        cols = ["f1_adhd", "f1_sex", "score", "acc_adhd", "acc_sex", "t_adhd", "t_sex"]
        diff = float(abs(pd.DataFrame(r["folds"])[cols].to_numpy() - pd.DataFrame(old["folds"])[cols].to_numpy()).max())
        print(f"[{variant}] equals the existing row {row_id}: mean score {r['mean']['score']:.4f} vs {old['mean']['score']:.4f}, "
              f"max abs fold difference {diff:.2e} -> {row_id} is reused, no new row", flush=True)
        assert diff < 1e-9, f"{row_id} is not the {variant} ablation"


if __name__ == "__main__":
    main()
