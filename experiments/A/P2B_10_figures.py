"""Phase 2b stage 10: figures under outputs/figures/A/.
  fig1_scores_main.png (+ .txt caption)  project score of the main rows only (at most 3000 px wide)
  per_fold_draft.png                     per-fold scores with FINAL included
  calibration_final.png                  A13 (reliability curves, A13_calibration_plot.py) of the FINAL out-of-fold
                                         probabilities (no refit: they are saved in results/oof/FINAL.csv)
"""
import matplotlib.image as mpimg

from experiments.A import final_tools as ft

STAGE = "10 figures"
MAIN_ROWS = ["E02-allpos", "E03", "E11-nested", "E14-best-lr-C0.01", "E19-nochain", "E19-chain", "E20-early",
             "E20-late", "E21-meta", "E21-conn", "E21-early", "E21-late", "E24-full", "E25-full", "FINAL"]
PER_FOLD_ROWS = ["E02-allpos", "E03", "E11-nested", "E14-best-lr-C0.01", "E21-meta", "E21-conn", "E21-early",
                 "E21-late", "FINAL"]


def main():
    ft.setup()
    from src import results
    from src.config import FIG_DIR
    from src.plots import plot_calibration_curves, plot_per_fold, plot_project_scores
    fig = FIG_DIR / "A"
    ids = [i for i in MAIN_ROWS if results.row_path(i).exists()]
    print("main rows:", ids, "| no row:", sorted(set(MAIN_ROWS) - set(ids)), flush=True)
    cap = plot_project_scores(ids, fig / "fig1_scores_main.png")
    (fig / "fig1_scores_main.txt").write_text(cap + "\n")
    width = mpimg.imread(fig / "fig1_scores_main.png").shape[1]
    assert width <= 3000, f"fig1_scores_main.png is {width} px wide"
    print(f"saved fig1_scores_main.png ({width} px wide)\n{cap}", flush=True)
    ids = [i for i in PER_FOLD_ROWS if results.row_path(i).exists()]
    plot_per_fold(ids, fig / "per_fold_draft.png")
    print("saved per_fold_draft.png for", ids, flush=True)
    plot_calibration_curves(["FINAL"], fig / "calibration_final.png")
    print("saved calibration_final.png", flush=True)


if __name__ == "__main__":
    main()
