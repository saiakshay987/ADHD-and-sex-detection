"""E15: node statistics (strength, mean, SD, |strength|, positive and negative strength; 1,200 columns)."""
from experiments.C.common import run_sex
from src.models_sex import conn_spec

if __name__ == "__main__":
    run_sex("E15-lgbm", "Sex: metadata + node statistics (incl. +/- strength) -> LightGBM defaults",
            conn_spec("sex", "nodestats", "lgbm"))
    run_sex("E15-lr", "Sex: metadata + node statistics (incl. +/- strength) -> logistic regression (C=1)",
            conn_spec("sex", "nodestats", "lr"))
