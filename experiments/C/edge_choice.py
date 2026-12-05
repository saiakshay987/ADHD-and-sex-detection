"""The best edge-vector configuration (Fisher-z based pca / topk / fisherz rows), reused by the
normalisation, harmonisation and alternative-edge rows so they differ only in the edge input."""
from experiments.C.common import best_of, done
from experiments.C.configs import P1_CONFIGS


def best_edge_config():
    cands = [e for e, (rep, _, _) in P1_CONFIGS.items() if rep in ("pca", "topk", "fisherz") and done(e)]
    best = best_of(cands)
    rep, model, params = P1_CONFIGS[best]
    return best, (None if rep == "fisherz" else rep), model, dict(params)
