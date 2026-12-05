"""Shared helpers for the B experiment scripts: row lookup, 'keep only if better by more than one fold SD',
and a small JSON record of the choices made (results/B_choices.json)."""
from __future__ import annotations

import json

from src import results
from src.config import RESULTS_DIR

CHOICES_PATH = RESULTS_DIR / "B_choices.json"


def load_choices() -> dict:
    return json.loads(CHOICES_PATH.read_text()) if CHOICES_PATH.exists() else {}


def save_choice(key: str, value) -> None:
    c = load_choices()
    c[key] = value
    CHOICES_PATH.write_text(json.dumps(c, indent=2) + "\n")


def row(exp_id: str) -> dict:
    return results.load_rows([exp_id])[0]


def mean_sd(exp_id: str, key: str = "f1_adhd") -> tuple[float, float]:
    r = row(exp_id)
    return r["mean"][key], r["sd"][key]


def pick_best(candidates: list[str], baseline: str, key: str = "f1_adhd") -> dict:
    """Best candidate by mean ``key``; 'decisive' when it beats ``baseline`` by more than the baseline's fold SD
    (the rule used to decide whether a change is kept)."""
    base_m, base_sd = mean_sd(baseline, key)
    best = max(candidates, key=lambda e: mean_sd(e, key)[0])
    gain = mean_sd(best, key)[0] - base_m
    return {"best": best, "baseline": baseline, "gain": round(gain, 4), "baseline_sd": round(base_sd, 4),
            "decisive": bool(best != baseline and gain > base_sd)}


def show(ids: list[str], keys=("f1_adhd", "f1_sex", "score")) -> None:
    for e in ids:
        r = row(e)
        print(f"{e:16s} " + "  ".join(f"{k} {r['mean'][k]:.3f}±{r['sd'][k]:.3f}" for k in keys)
              + f"   t_adhd={r['mean']['t_adhd']:.2f}")
