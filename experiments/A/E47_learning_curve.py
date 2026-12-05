"""E47: learning curve of the best meta spec (training rows subsampled, validation folds fixed).

Saves outputs/figures/A/learning_curve_draft.png and results/A_learning_curve_phase1.csv.
"""
from experiments.A.common import best_row, best_specs
from src.analysis import learning_curve_project
from src.config import FIG_DIR, RESULTS_DIR
from src.plots import plot_learning_curve

if __name__ == "__main__":
    best = best_row()
    print("best meta spec:", best["exp_id"], flush=True)
    per, summ = learning_curve_project(*best_specs(best), sizes=(0.2, 0.4, 0.6, 0.8, 1.0), verbose=True)
    per.insert(0, "reference_row", best["exp_id"])
    per.to_csv(RESULTS_DIR / "A_learning_curve_phase1.csv", index=False)
    plot_learning_curve(summ, FIG_DIR / "A" / "learning_curve_draft.png")
    print(summ.round(4).to_string(index=False))
