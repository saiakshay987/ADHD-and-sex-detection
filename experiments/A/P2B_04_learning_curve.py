"""Phase 2b stage 4 (E47 on the final model): learning curve, fast mode, via analysis.learning_curve_project.

Training rows of every outer fold are subsampled to 20/40/60/80/100 percent (stratified on the joint label), the
validation fold stays fixed. Writes results/A_phase2b_learning_curve_folds.csv and, last,
results/A_phase2b_learning_curve.csv (mean/SD per size) plus outputs/figures/A/learning_curve_final.png.
"""
from experiments.A import final_tools as ft

STAGE = "04 learning curve"
SIZES = (0.2, 0.4, 0.6, 0.8, 1.0)


def main():
    ft.setup()
    marker = ft.out("learning_curve.csv")
    if ft.skip_if_done(marker, STAGE):
        return
    from src.analysis import learning_curve_project
    from src.config import FIG_DIR
    from src.plots import plot_learning_curve
    X, ya, ys, folds = ft.load_data()
    timer = ft.Timer()
    per, summ = learning_curve_project(None, None, sizes=SIZES, data=(X, ya, ys, folds),
                                       cv_fn=ft.final_cv_fn(fast=True), verbose=True)
    per["mode"] = "fast"
    per["seconds_total"] = timer.seconds
    per.to_csv(ft.out("learning_curve_folds.csv"), index=False)
    plot_learning_curve(summ, FIG_DIR / "A" / "learning_curve_final.png")
    summ.to_csv(marker, index=False)
    print(summ.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
