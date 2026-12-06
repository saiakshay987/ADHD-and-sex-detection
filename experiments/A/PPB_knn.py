"""PP-B: KNN imputation (StandardScaler -> KNNImputer(k=5)) of the numeric metadata, both targets."""
from experiments.A.common import SETTINGS, meta_row

if __name__ == "__main__":
    meta_row("PPB-lr-knn", f"Logistic regression, metadata, KNN imputation (k=5); {SETTINGS}",
             model="lr", impute="knn")
    meta_row("PPB-lgbm-knn", f"LightGBM, metadata, KNN imputation (k=5); {SETTINGS}",
             model="lgbm", impute="knn")
