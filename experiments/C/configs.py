"""exp_id -> (rep, model, params) of C's metadata + connectome sex rows, so later steps (connectome-only
rows, hand-off) can rebuild the same model with conn_spec(target, rep, model, with_meta, **params)."""
from experiments.C.E12_separate_sets import FAST

P1_CONFIGS = {
    "E12-split": ("fisherz", "lgbm", dict(FAST)),
    **{f"E13-pca{n}": ("pca", "lr", {"n_components": n}) for n in (50, 100, 200, 400)},
    **{f"E13-pca{n}-lgbm": ("pca", "lgbm", {"n_components": n}) for n in (50, 100, 200, 400)},
    **{f"E14-a{a}": ("tangent", "lr", {"shrinkage": a, "C": 1.0}) for a in (0.05, 0.1, 0.2)},
    "E15-lgbm": ("nodestats", "lgbm", {}),
    "E15-lr": ("nodestats", "lr", {}),
    **{f"E16-f-k{k}-lr": ("topk", "lr", {"k": k, "score": "f_classif"}) for k in (100, 300, 1000)},
    "E16-mi-k300-lr": ("topk", "lr", {"k": 300, "score": "mutual_info", "prefilter_k": 3000}),
    "E16-f-k300-lgbm": ("topk", "lgbm", {"k": 300, "score": "f_classif"}),
}


def tangent_extra_configs(a: float) -> dict:
    return {"E14-best-linsvm": ("tangent", "linsvm", {"shrinkage": a}),
            **{f"E14-best-lr-C{C}": ("tangent", "lr", {"shrinkage": a, "C": C}) for C in (0.01, 0.1)}}
