"""A6 draft: per-fold project scores of representative rows (all-positive baseline, Phase 1 anchors, E21)."""
from src import results
from src.config import FIG_DIR
from src.plots import plot_per_fold

IDS = ["E02-allpos", "E03", "E11-nested", "E14-best-lr-C0.01", "E21-meta", "E21-conn", "E21-early"]

if __name__ == "__main__":
    ids = [i for i in IDS if results.row_path(i).exists()]
    skipped = sorted(set(IDS) - set(ids))
    plot_per_fold(ids, FIG_DIR / "A" / "per_fold_draft.png")
    print("saved outputs/figures/A/per_fold_draft.png for", ids, "| skipped (no row):", skipped)
