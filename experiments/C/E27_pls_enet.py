"""E27: supervised reductions of Fisher-z edges: PLS scores and an elastic-net selector, then LR."""
import os

from experiments.C.common import run_sex
from src.models_sex import conn_spec

if __name__ == "__main__":
    for n in (5, 20, 50):
        run_sex(f"E27-pls{n}", f"Sex: metadata + PLS-{n} scores of Fisher-z edges (fitted per fold) -> "
                "logistic regression", conn_spec("sex", "pls", "lr", n_components=n))
    it = int(os.environ.get("ENET_MAX_ITER", 200))
    run_sex("E27-enet", f"Sex: metadata + Fisher-z edges kept by an elastic-net LR selector (saga, C=0.1, "
            f"l1_ratio=0.5, balanced, max_iter={it}) -> logistic regression; reduction: selector run on the "
            "top-5000 ANOVA-F edges of the training fold (all 19,900 edges ~100 s per fit, >40 min per row)",
            conn_spec("sex", "enet", "lr", l1_C=0.1, l1_ratio=0.5, l1_max_iter=it, prefilter_k=5000))
