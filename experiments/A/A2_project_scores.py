"""A2 draft: project-score bar chart of every saved row (E02-allpos included) -> outputs/figures/A/.

Also writes the caption next to the figure. Run from the repo root: python -m experiments.A.A2_project_scores
"""
from src import results
from src.config import FIG_DIR
from src.plots import plot_project_scores

if __name__ == "__main__":
    ids = [r["exp_id"] for r in results.load_rows()]
    assert "E02-allpos" in ids
    out = FIG_DIR / "A" / "fig1_scores_draft.png"
    caption = plot_project_scores(ids, out)
    out.with_suffix(".txt").write_text(caption + "\n")
    print(f"saved {out} ({len(ids)} rows)\n{caption}")
