"""PP-C: encoding of the nominal metadata columns (one-hot, native, ordinal codes), both targets."""
from experiments.A.common import SETTINGS, meta_row

ROWS = [("PPC-lgbm-onehot", "LightGBM", "lgbm", "onehot", "one-hot"),
        ("PPC-lgbm-native", "LightGBM", "lgbm", "native", "native categoricals"),
        ("PPC-lgbm-ordinal", "LightGBM", "lgbm", "ordinal", "ordinal integer codes"),
        ("PPC-lr-onehot", "Logistic regression", "lr", "onehot", "one-hot"),
        ("PPC-lr-ordinal", "Logistic regression", "lr", "ordinal", "ordinal integer codes")]

if __name__ == "__main__":
    for exp_id, name, model, enc, what in ROWS:
        meta_row(exp_id, f"{name}, metadata, nominal columns as {what}; {SETTINGS}", model=model, encode=enc)
