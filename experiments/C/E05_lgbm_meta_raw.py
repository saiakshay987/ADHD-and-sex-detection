"""E05 Baseline 3: LightGBM defaults on metadata + raw edges, both targets (P0: fixed 0.5, no weights)."""
from experiments.C.common import P0, run_sex
from src.models_sex import conn_spec

if __name__ == "__main__":
    run_sex("E05", "Baseline 3: LightGBM defaults, metadata (ordinal codes) + raw edges, both targets",
            conn_spec("sex", "raw", "lgbm"), spec_adhd=conn_spec("adhd", "raw", "lgbm"),
            focus="both", conv=P0)
