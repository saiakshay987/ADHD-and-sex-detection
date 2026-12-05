"""E41 ComBat and E43 confound regression of Fisher-z edges, fitted on the training fold only
(scan location as batch / site dummies, age as covariate; never the label), followed by the best
edge-vector reduction and model. Validation children with a scan location unseen in the training
fold: 0 in every fold (2 children have a missing location and get the training-fold mode)."""
from experiments.C.common import run_sex
from experiments.C.edge_choice import best_edge_config
from src.models_sex import conn_spec

if __name__ == "__main__":
    src_id, then, model, params = best_edge_config()
    tail = f"then {then or 'no reduction'} -> {model} (config of {src_id})"
    run_sex("E41-combat", "Sex: metadata + ComBat-harmonised Fisher-z edges (neuroHarmonize, scan location "
            f"batch, age covariate, fitted per training fold; 0 validation children with unseen sites), {tail}",
            conn_spec("sex", "combat", model, then=then, **params))
    run_sex("E43-confreg", "Sex: metadata + Fisher-z edges with age + scan-location dummies regressed out "
            f"(OLS per edge, fitted per training fold), {tail}",
            conn_spec("sex", "confreg", model, then=then, **params))
