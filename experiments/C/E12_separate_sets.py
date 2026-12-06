"""E12: separate feature sets per target vs metadata + Fisher-z edges for both (LightGBM).

Reduction: LightGBM on 19,900 edges takes about 2 minutes per fit and a nested row needs 25 fits
per target, so these rows use colsample_bytree=0.3 with column-wise histograms (recorded in the row).
"""
from experiments.C.common import run_sex
from src.models_sex import conn_spec
from src.reference import reference_meta_spec

FAST = {"colsample_bytree": 0.3, "force_row_wise": False, "force_col_wise": True}

if __name__ == "__main__":
    run_sex("E12-all", "LightGBM, metadata + Fisher-z edges for both targets (colsample_bytree=0.3 "
            "to fit the time budget)", conn_spec("sex", "fisherz", "lgbm", **FAST),
            spec_adhd=conn_spec("adhd", "fisherz", "lgbm", **FAST), focus="both")
    run_sex("E12-split", "Separate sets: reference metadata LightGBM for ADHD; LightGBM metadata + "
            "Fisher-z edges for sex (colsample_bytree=0.3)", conn_spec("sex", "fisherz", "lgbm", **FAST),
            spec_adhd=reference_meta_spec("adhd"), focus="sex")
