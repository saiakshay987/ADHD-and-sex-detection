"""Phase 2b stage 8 (E42's second half): the final model with the site, enrol-year and scan-location columns dropped.

Phase 1 E42 ran every spec with the site columns kept and dropped. The final model keeps them, so this stage runs
the same two analyses (fast mode) with the columns removed inside the pipelines (ft.drop_site_spec): the shared
5-fold CV and leave-one-site-out. Compare with stage 4 (fraction 1.0) and stage 7. Writes
results/A_phase2b_nosite_cv.csv and, last, results/A_phase2b_nosite_loso.csv.
"""
import pandas as pd

from experiments.A import final_tools as ft

STAGE = "08 site columns dropped"


def main():
    ft.setup()
    marker = ft.out("nosite_loso.csv")
    if ft.skip_if_done(marker, STAGE):
        return
    from src.analysis import leave_one_site_out
    X, ya, ys, folds = ft.load_data()
    fn = ft.final_cv_fn(fast=True, specs=ft.final_specs_nosite())
    f_cv = ft.out("nosite_cv.csv")
    if not f_cv.exists():
        timer = ft.Timer()
        rows, _ = fn(X, ya, ys, folds)
        df = pd.DataFrame(rows)
        df["mode"], df["seconds_total"] = "fast", timer.seconds
        df.to_csv(f_cv, index=False)
        print(df[["fold", "f1_adhd", "f1_sex", "score"]].round(4).to_string(index=False), flush=True)
    timer = ft.Timer()
    df = leave_one_site_out(None, None, data=(X, ya, ys, folds), cv_fn=fn)
    df["mode"], df["seconds_total"] = "fast", timer.seconds
    print(df[["site", "n_valid", "f1_adhd", "f1_sex", "score"]].round(3).to_string(index=False), flush=True)
    df.to_csv(marker, index=False)


if __name__ == "__main__":
    main()
