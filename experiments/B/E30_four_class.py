"""E30 joint 4-class LightGBM (custom runner, results.save_row)."""
from experiments.B.common import row, save_choice, show
from src.ensemble import four_class_cv

if __name__ == "__main__":
    four_class_cv(overwrite=True)
    show(["E11-nested", "E22-lgbm", "E30-4class"])
