"""PP-E ablation: node statistics without the positive/negative strength split (compare with E15)."""
from experiments.C.common import best_of, run_sex
from src.models_sex import conn_spec

if __name__ == "__main__":
    best = best_of(["E15-lr", "E15-lgbm"])
    model = best.split("-")[1]
    run_sex("PPE-posneg-off", f"Sex: metadata + node statistics WITHOUT +/- strength (800 columns) -> "
            f"{model} (model of the better E15 row, {best})", conn_spec("sex", "nodestats", model, posneg=False))
