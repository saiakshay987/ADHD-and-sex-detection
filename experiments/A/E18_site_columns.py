"""E18: keep or drop the enrol-year / study-site / scan-location columns (both targets, same variant).

E18-keep / E18-drop are the LightGBM rows (native NaN, native categoricals). E18-lr-keep / E18-lr-drop
repeat the switch for logistic regression (median, one-hot, standard scaler) so the recommendation
has evidence for both model families.
"""
from experiments.A.common import SETTINGS, meta_row

if __name__ == "__main__":
    for tag, drop in (("keep", False), ("drop", True)):
        word = "dropped" if drop else "kept"
        meta_row(f"E18-{tag}", f"LightGBM, metadata, site/year/scan columns {word}; {SETTINGS}",
                 model="lgbm", impute="native", encode="native", drop_site=drop)
    for tag, drop in (("keep", False), ("drop", True)):
        word = "dropped" if drop else "kept"
        meta_row(f"E18-lr-{tag}", f"Logistic regression, metadata, site/year/scan columns {word}; {SETTINGS}",
                 model="lr", impute="median", encode="onehot", scale="standard", drop_site=drop)
