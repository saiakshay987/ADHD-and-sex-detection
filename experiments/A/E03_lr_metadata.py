"""E03: Baseline 1, logistic regression on metadata (median, one-hot, standard scaler); P0 conventions."""
from experiments.A.common import meta_row

if __name__ == "__main__":
    meta_row("E03", "Baseline 1: logistic regression, metadata", model="lr", impute="median",
             encode="onehot", scale="standard", sample_weight="none", threshold="fixed")
