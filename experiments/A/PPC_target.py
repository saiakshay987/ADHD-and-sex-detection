"""PP-C: cross-fitted TargetEncoder for the nominal metadata columns (LightGBM)."""
from experiments.A.common import SETTINGS, meta_row

if __name__ == "__main__":
    meta_row("PPC-lgbm-target", f"LightGBM, metadata, nominal columns target-encoded (cross-fitted); {SETTINGS}",
             model="lgbm", encode="target")
