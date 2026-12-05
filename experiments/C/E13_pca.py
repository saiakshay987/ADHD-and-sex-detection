"""E13: PCA on Fisher-z edges (VarianceThreshold first, fitted per fold), metadata + PCA -> LR for sex."""
from experiments.C.common import best_of, run_sex
from src.models_sex import conn_spec

SIZES = (50, 100, 200, 400)

if __name__ == "__main__":
    for n in SIZES:
        run_sex(f"E13-pca{n}", f"Sex: metadata + PCA-{n} of Fisher-z edges -> logistic regression (C=1)",
                conn_spec("sex", "pca", "lr", n_components=n))
    best = best_of([f"E13-pca{n}" for n in SIZES])
    n = int(best.split("pca")[1])
    run_sex(f"E13-pca{n}-lgbm", f"Sex: metadata + PCA-{n} of Fisher-z edges -> LightGBM defaults "
            f"(best PCA size from E13-pca*)", conn_spec("sex", "pca", "lgbm", n_components=n))
