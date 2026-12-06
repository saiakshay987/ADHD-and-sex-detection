"""Phase 2b stage 7 (E42 on the final model): leave-one-site-out, fast mode, via analysis.leave_one_site_out.

The study site only forms the folds. Note: the final model KEEPS the site, enrol-year and scan-location columns
(Phase 1's recommended metadata drops them), so a held-out site is an unseen category for those columns.
Writes results/A_phase2b_loso.csv (per site, with the mean and the size-weighted mean in the summary json).
"""
import json

import pandas as pd

from experiments.A import final_tools as ft

STAGE = "07 leave-one-site-out"


def main():
    ft.setup()
    marker = ft.out("loso.csv")
    if ft.skip_if_done(marker, STAGE):
        return
    from src.analysis import leave_one_site_out
    X, ya, ys, folds = ft.load_data()
    timer = ft.Timer()
    df = leave_one_site_out(None, None, data=(X, ya, ys, folds), cv_fn=ft.final_cv_fn(fast=True))
    w = (df["score"] * df["n_valid"]).sum() / df["n_valid"].sum()
    df["mode"], df["seconds_total"] = "fast", timer.seconds
    print(df[["site", "n_valid", "n_adhd", "n_female", "f1_adhd", "f1_sex", "score", "t_adhd", "t_sex"]]
          .round(3).to_string(index=False))
    print(f"mean over sites {df['score'].mean():.4f}; size-weighted {w:.4f}; "
          f"mean without site 2 {df[df['site'] != 2]['score'].mean():.4f}", flush=True)
    ft.out("loso_summary.json").write_text(json.dumps(
        {"mean_score": float(df["score"].mean()), "size_weighted_score": float(w),
         "mean_score_without_site_2": float(df[df["site"] != 2]["score"].mean())}, indent=1))
    df.to_csv(marker, index=False)


if __name__ == "__main__":
    main()
