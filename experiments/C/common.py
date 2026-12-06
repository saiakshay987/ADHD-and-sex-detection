"""Shared helpers for Person C's experiment scripts (row runner and conventions)."""
from __future__ import annotations

import sys

from src.cv import run_cv
from src.reference import reference_meta_spec
from src.results import row_path

OWNER = "C"
P1 = {"sample_weight": "2x", "threshold": "nested"}
P0 = {"sample_weight": "none", "threshold": "fixed"}


def done(exp_id: str) -> bool:
    return row_path(exp_id).exists()


def run_sex(exp_id: str, description: str, spec_sex, spec_adhd=None, focus: str = "sex",
            conv: dict = P1, **kw):
    """One Table 1 row with C's sex spec and the reference ADHD model (skip if already saved)."""
    if done(exp_id):
        print(f"[{exp_id}] already saved, skipped", flush=True)
        return None
    spec_adhd = spec_adhd or reference_meta_spec("adhd")
    res = run_cv(exp_id, OWNER, description, spec_adhd, spec_sex, focus=focus, **conv, **kw)
    res.summary()
    sys.stdout.flush()
    return res


def run_adhd(exp_id: str, description: str, spec_adhd, conv: dict = P1, **kw):
    """One Table 1 row with C's ADHD spec and the reference sex model (focus='adhd')."""
    if done(exp_id):
        print(f"[{exp_id}] already saved, skipped", flush=True)
        return None
    res = run_cv(exp_id, OWNER, description, spec_adhd, reference_meta_spec("sex"), focus="adhd",
                 **conv, **kw)
    res.summary()
    sys.stdout.flush()
    return res


def mean_sd(exp_id: str, key: str = "f1_sex") -> tuple[float, float]:
    from src.results import load_rows
    r = load_rows([exp_id])[0]
    return r["mean"][key], r["sd"][key]


def best_of(exp_ids, key: str = "f1_sex") -> str:
    """The saved row with the highest mean ``key`` among ``exp_ids`` (ties: first listed)."""
    ids = [e for e in exp_ids if done(e)]
    if not ids:
        raise RuntimeError(f"none of {list(exp_ids)} has been run")
    return max(ids, key=lambda e: mean_sd(e, key)[0])
