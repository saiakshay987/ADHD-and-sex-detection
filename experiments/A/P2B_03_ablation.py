"""Phase 2b stage 3: one-at-a-time ablations of the final model (full mode, nothing saved to results/rows).

  no-weights       use_weights=False (nested thresholds still tuned with the metric weights)
  fixed-threshold  threshold='fixed' (0.5 for both targets)
  no-connectome    use_connectome=False (Sex uses the metadata-only model, as in the final_specs switch)
Chart: FINAL (B's saved row), the three ablations and E02-allpos -> outputs/figures/A/ablation_final.png.
Per-variant files results/A_phase2b_ablation_<variant>.csv are written as each finishes (the stage resumes);
results/A_phase2b_ablation.csv (all variants, per fold) is written last.
"""
import json

import pandas as pd

from experiments.A import final_tools as ft

STAGE = "03 ablation"
VARIANTS = {"no-weights": dict(use_weights=False), "fixed-threshold": dict(threshold="fixed"),
            "no-connectome": dict(use_connectome=False)}


def main():
    ft.setup()
    marker = ft.out("ablation.csv")
    if ft.skip_if_done(marker, STAGE):
        return
    from src import results
    from src.config import FIG_DIR
    from src.ensemble import run_final
    from src.plots import plot_ablation
    meta = {}
    for name, kw in VARIANTS.items():
        f = ft.out(f"ablation_{name}.csv")
        if f.exists():
            print(f"[{STAGE}] {name} exists, skipping", flush=True)
            continue
        print(f"[{STAGE}] {name}", flush=True)
        r = run_final(f"FINAL-A-abl-{name}", save=False, fast=False, verbose=True, **kw)
        df = pd.DataFrame(r["folds"])
        df.insert(0, "variant", name)
        df["seconds_total"] = r["seconds"]
        df.to_csv(f, index=False)
    allv = pd.concat([pd.read_csv(ft.out(f"ablation_{n}.csv")) for n in VARIANTS], ignore_index=True)
    final, base = (pd.DataFrame(r["folds"]) for r in results.load_rows(["FINAL", "E02-allpos"]))
    items = {"FINAL": final, **{n: allv[allv["variant"] == n] for n in VARIANTS}, "E02-allpos": base}
    plot_ablation(items, FIG_DIR / "A" / "ablation_final.png")
    for label, d in (("FINAL", final), ("E02-allpos", base)):
        d = d.copy()
        d.insert(0, "variant", label)
        allv = pd.concat([allv, d[[c for c in allv.columns if c in d.columns]]], ignore_index=True)
    allv.to_csv(marker, index=False)
    print(allv.groupby("variant")[["f1_adhd", "f1_sex", "score"]].agg(["mean", "std"]).round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
