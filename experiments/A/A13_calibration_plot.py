"""A13: reliability curves of the E29 rows (out-of-fold probabilities) -> outputs/figures/A/calibration_draft.png."""
from src.config import FIG_DIR
from src.plots import plot_calibration_curves

IDS = [f"E29-{m}-{c}" for m in ("lgbm", "lr") for c in ("none", "isotonic", "sigmoid")]

if __name__ == "__main__":
    plot_calibration_curves(IDS, FIG_DIR / "A" / "calibration_draft.png")
    print("saved outputs/figures/A/calibration_draft.png for", IDS)
