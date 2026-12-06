"""A6 draft: per-fold project scores of representative rows."""
from experiments.A.common import best_row
from src.config import FIG_DIR
from src.plots import plot_per_fold

IDS = ["E02", "E03", "E17-lr-median", "E17-lgbm-native", "E29-lr-isotonic", "E29-lgbm-isotonic"]

if __name__ == "__main__":
    plot_per_fold(IDS, FIG_DIR / "A" / "per_fold_draft.png")
    print("saved outputs/figures/A/per_fold_draft.png for", IDS)
