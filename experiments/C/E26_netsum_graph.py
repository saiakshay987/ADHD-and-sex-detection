"""E26: network summaries (KMeans k=7 regions clustered per training fold) and cached graph metrics."""
from experiments.C.common import run_sex
from src.models_sex import conn_spec

if __name__ == "__main__":
    run_sex("E26-netsum", "Sex: metadata + network summaries (KMeans k=7 on training-fold region "
            "profiles, 28 within/between means) -> logistic regression", conn_spec("sex", "netsum", "lr"))
    run_sex("E26-graph", "Sex: metadata + cached graph metrics (densities 0.1/0.2/0.3, global + node "
            "level) -> logistic regression", conn_spec("sex", "graph", "lr"))
    run_sex("E26-both", "Sex: metadata + network summaries (k=7) + graph metrics -> logistic regression",
            conn_spec("sex", "netgraph", "lr"))
