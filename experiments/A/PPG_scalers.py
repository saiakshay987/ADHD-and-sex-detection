"""PP-G: scalers for logistic regression on metadata (RobustScaler, QuantileTransformer(normal))."""
from experiments.A.common import SETTINGS, meta_row

if __name__ == "__main__":
    meta_row("PPG-lr-robust", f"Logistic regression, metadata, RobustScaler; {SETTINGS}",
             model="lr", scale="robust")
    meta_row("PPG-lr-quantile", f"Logistic regression, metadata, QuantileTransformer (normal); {SETTINGS}",
             model="lr", scale="quantile")
