"""Phase 2b stage 6 (E40 on the final model): repeated stratified 5-fold CV, fast mode, via analysis.repeated_cv.

3 repeats (2 if the full FINAL run took more than 300 s) with a NEW fold seed (REPEAT_SEED = 1042). With the default
seed 42 the first repeat is the shared 5-fold partition (checked: identical), so Phase 1 E40 repeat 0 was the shared
folds. Checkpoint after every repeat (results/A_phase2b_repeated_cv_ckpt.csv). Writes, last,
results/A_phase2b_repeated_cv.csv with levels fold / repeat / overall.
"""
import math

import pandas as pd

from experiments.A import final_tools as ft

STAGE = "06 repeated CV"
M = ["f1_adhd", "f1_sex", "score"]


def main():
    ft.setup()
    marker = ft.out("repeated_cv.csv")
    if ft.skip_if_done(marker, STAGE):
        return
    from src.analysis import repeated_cv
    n_rep = math.ceil(ft.N_REPEATS / 2) if ft.slow_machine() else ft.N_REPEATS
    print(f"[{STAGE}] repeats = {n_rep}, fold seed {ft.REPEAT_SEED}", flush=True)
    X, ya, ys, folds = ft.load_data()
    timer = ft.Timer()
    df = repeated_cv(None, None, n_repeats=n_rep, seed=ft.REPEAT_SEED, data=(X, ya, ys, folds),
                     cv_fn=ft.final_cv_fn(fast=True), checkpoint=ft.out("repeated_cv_ckpt.csv"), verbose=True)
    out = [{"level": "fold", "repeat": int(r["repeat"]), "fold": int(r["fold"]), **{m: r[m] for m in M}}
           for _, r in df.iterrows()]
    rep = df.groupby("repeat")[M].mean()
    out += [{"level": "repeat", "repeat": int(k), **r.to_dict()} for k, r in rep.iterrows()]
    out.append({"level": "overall", "n_repeats": n_rep, "fold_seed": ft.REPEAT_SEED, "mode": "fast",
                "seconds_total": timer.seconds,
                **{m: df[m].mean() for m in M},
                **{f"{m}_sd_over_folds": df[m].std(ddof=1) for m in M},
                **{f"{m}_sd_over_repeat_means": rep[m].std(ddof=1) for m in M}})
    res = pd.DataFrame(out)
    print(res[res["level"] != "fold"].round(4).to_string(index=False), flush=True)
    res.to_csv(marker, index=False)


if __name__ == "__main__":
    main()
