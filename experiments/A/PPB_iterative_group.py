"""PP-B: IterativeImputer and group-wise (scan-location) median imputation of the numeric metadata."""
from experiments.A.common import SETTINGS, meta_row

if __name__ == "__main__":
    for model, name in (("lr", "Logistic regression"), ("lgbm", "LightGBM")):
        meta_row(f"PPB-{model}-iterative", f"{name}, metadata, IterativeImputer; {SETTINGS}",
                 model=model, impute="iterative")
        meta_row(f"PPB-{model}-group", f"{name}, metadata, median by scan location; {SETTINGS}",
                 model=model, impute="group")
