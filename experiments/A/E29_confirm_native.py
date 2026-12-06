"""E29 confirmation: calibration on the LightGBM FAMILY DEFAULT (native NaN, native categoricals).

E29-lgbm-* calibrated the best P1 LightGBM spec, which used median + indicator imputation. The
recommendation rule keeps native NaN (the indicator variant did not beat it by one fold SD), so the
calibration evidence is repeated on exactly the recommended preprocessing.
"""
from experiments.A.common import SETTINGS, meta_row
from src.calibration import calibrated

if __name__ == "__main__":
    for method in ("isotonic", "sigmoid"):
        meta_row(f"E29-lgbm-native-{method}",
                 f"LightGBM, metadata native NaN and categoricals, calibration {method} (cv=3); {SETTINGS}",
                 model="lgbm", wrap=lambda s, m=method: calibrated(s, m))
