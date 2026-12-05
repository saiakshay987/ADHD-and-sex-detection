"""E14: tangent-space connectome (shrinkage a, Riemannian reference mean per training fold).

The reference mean starts from the log-Euclidean mean and runs 3 Riemannian iterations (within
distance ~0.08 of the converged mean; a child is ~14 from it), to keep a row near 30 minutes; fitted steps are memoised across rows when C_CACHE_DIR is set.
"""
from experiments.C.common import best_of, run_sex
from src.models_sex import conn_spec

ALPHAS = (0.05, 0.1, 0.2)


def best_alpha() -> float:
    return float(best_of([f"E14-a{a}" for a in ALPHAS]).split("-a")[1])


if __name__ == "__main__":
    for a in ALPHAS:
        run_sex(f"E14-a{a}", f"Sex: metadata + tangent space (shrinkage {a}) -> logistic regression (C=1)",
                conn_spec("sex", "tangent", "lr", shrinkage=a, C=1.0))
    a = best_alpha()
    run_sex("E14-best-linsvm", f"Sex: metadata + tangent space (shrinkage {a}, best of E14-a*) -> "
            "linear SVM (C=1, sigmoid-calibrated, cv=3)", conn_spec("sex", "tangent", "linsvm", shrinkage=a))
    for C in (0.01, 0.1):
        run_sex(f"E14-best-lr-C{C}", f"Sex: metadata + tangent space (shrinkage {a}) -> logistic "
                f"regression C={C} (fixed C, a separate row, not tuned on validation folds)",
                conn_spec("sex", "tangent", "lr", shrinkage=a, C=C))
