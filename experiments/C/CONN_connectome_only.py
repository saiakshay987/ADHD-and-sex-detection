"""Connectome-only models for both targets (for B's ensemble and A's modality ablation).

The two best representations (by their best metadata + connectome sex row, mean weighted Sex F1)
are refitted without the metadata: CONN-<rep>-adhd (focus='adhd', reference metadata model for sex)
and CONN-<rep>-sex (focus='sex', reference metadata model for ADHD).
"""
import json
import sys

from experiments.C.common import done, mean_sd, run_adhd, run_sex
from experiments.C.configs import P1_CONFIGS, tangent_extra_configs
from experiments.C.E14_tangent import best_alpha
from src.models_sex import conn_spec


def all_configs() -> dict:
    cfg = dict(P1_CONFIGS)
    try:
        cfg.update(tangent_extra_configs(best_alpha()))
    except RuntimeError:
        pass
    return {e: c for e, c in cfg.items() if done(e)}


def best_reps(n: int = 2) -> list[tuple[str, str]]:
    """[(rep, exp_id)] of the n representations whose best sex row is highest."""
    best = {}
    for e, (rep, _, _) in all_configs().items():
        if rep not in best or mean_sd(e)[0] > mean_sd(best[rep])[0]:
            best[rep] = e
    ranked = sorted(best.items(), key=lambda kv: -mean_sd(kv[1])[0])
    return ranked[:n]


if __name__ == "__main__":
    picks = best_reps(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
    print("best representations:", picks, flush=True)
    for rep, src_id in picks:
        _, model, params = all_configs()[src_id]
        desc = f"connectome only: {rep} -> {model} {json.dumps(params)} (config of {src_id}), no metadata"
        run_adhd(f"CONN-{rep}-adhd", "ADHD " + desc, conn_spec("adhd", rep, model, with_meta=False, **params))
        run_sex(f"CONN-{rep}-sex", "Sex " + desc, conn_spec("sex", rep, model, with_meta=False, **params))
