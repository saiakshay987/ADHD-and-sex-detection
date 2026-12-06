"""E17: missing-value handling on metadata (median, median + indicator, native NaN), both targets."""
from experiments.A.common import SETTINGS, meta_row

ROWS = [("E17-lgbm-median", "LightGBM", "lgbm", "median", "median imputation"),
        ("E17-lgbm-indicator", "LightGBM", "lgbm", "indicator", "median imputation + missing indicators"),
        ("E17-lgbm-native", "LightGBM", "lgbm", "native", "native NaN"),
        ("E17-lr-median", "Logistic regression", "lr", "median", "median imputation"),
        ("E17-lr-indicator", "Logistic regression", "lr", "indicator",
         "median imputation + missing indicators")]

if __name__ == "__main__":
    for exp_id, name, model, impute, what in ROWS:
        meta_row(exp_id, f"{name}, metadata, {what}; {SETTINGS}", model=model, impute=impute)
