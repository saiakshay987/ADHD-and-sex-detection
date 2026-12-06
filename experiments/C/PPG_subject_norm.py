"""PP-G / PP-E per-subject normalisation: row-z-scored edges and mean-edge-regressed edges, each with
the model of the best edge-vector representation (Fisher-z based: pca / topk / fisherz)."""
from experiments.C.common import run_sex
from experiments.C.edge_choice import best_edge_config
from src.models_sex import conn_spec

if __name__ == "__main__":
    best, then, model, params = best_edge_config()
    for exp_id, block_rep, what in (("PPG-subjz", "subjz", "row-wise z-scored edges"),
                                    ("PPE-meanreg", "meanreg", "mean-edge regressed edges")):
        run_sex(exp_id, f"Sex: metadata + {what} -> same reduction/model as {best} (then {then}, {model}, {params})",
                conn_spec("sex", block_rep, model, then=then, **params))
