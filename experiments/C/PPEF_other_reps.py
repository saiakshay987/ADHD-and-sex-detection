"""Other connectome representations: eigen-spectrum, partial correlations, ICA, NMF, Boruta."""
from experiments.C.common import run_sex
from experiments.C.edge_choice import best_edge_config
from src.models_sex import conn_spec

if __name__ == "__main__":
    src_id, then, model, params = best_edge_config()
    run_sex("PPE-eigen", "Sex: metadata + top-50 eigenvalues of each connectome -> logistic regression",
            conn_spec("sex", "eigen", "lr"))
    run_sex("PPE-partial", f"Sex: metadata + approximate partial-correlation edges (shrinkage 0.1), then "
            f"{then or 'no reduction'} -> {model} (config of {src_id})",
            conn_spec("sex", "partial", model, then=then, **params))
    run_sex("PPF-ica", "Sex: metadata + FastICA-50 of Fisher-z edges (fitted per fold) -> logistic regression",
            conn_spec("sex", "ica", "lr", n_components=50))
    run_sex("PPF-nmf", "Sex: metadata + NMF-50 of raw edges shifted by +1 (fitted per fold) -> logistic "
            "regression; reduction: NMF max_iter=100 (500 took ~120 s per fit, ~50 min per row)",
            conn_spec("sex", "nmf", "lr", n_components=50, nmf_max_iter=100))
    run_sex("PPF-boruta", "Sex: metadata + Boruta-confirmed Fisher-z edges (after top-1000 ANOVA F filter, "
            "RF depth 5) -> logistic regression; reduction: Boruta max_iter=20 (100 took ~250 s per fit, "
            "~1.7 h per row)", conn_spec("sex", "boruta", "lr", prefilter_k=1000, boruta_max_iter=20))
