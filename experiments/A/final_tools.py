"""Shared helpers for the Phase 2b analyses of the frozen final model (results/FINAL_CONFIG.json).

Only the 970 train-dev children and the shared folds are used here: nothing in this module loads the held-out
children. Every stage script (experiments/A/P2B_*.py) imports from here.
"""
from __future__ import annotations

import os
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

CACHE_DIR = "/home/dokkaebi/prml_cache/c_cache"
LOG_DIR = Path("/home/dokkaebi/prml_cache/logs")
MIN_FREE_GB = 6.0
N_PERM, N_REPEATS, REPEAT_SEED = 50, 3, 1042      # REPEAT_SEED != SEED: repeat 0 with SEED is the shared folds
SLOW_SECONDS = 300.0                              # full run_final slower than this: halve permutations / repeats


def setup() -> None:
    """Environment of every stage: warm tangent cache (never under /tmp), no noisy warnings."""
    os.environ.setdefault("C_CACHE_DIR", CACHE_DIR)
    if os.environ["C_CACHE_DIR"].startswith("/tmp"):
        sys.exit("C_CACHE_DIR must not be under /tmp (RAM-backed tmpfs)")
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)


def free_gb(path: str = "/") -> float:
    return shutil.disk_usage(path).free / 1e9


def check_disk() -> None:
    if free_gb() < MIN_FREE_GB:
        sys.exit(f"STOP: only {free_gb():.1f} GB free on / (need {MIN_FREE_GB} GB)")


def out(name: str) -> Path:
    """results/A_phase2b_<name>"""
    from src.config import RESULTS_DIR
    return RESULTS_DIR / f"A_phase2b_{name}"


def load_data(use_connectome: bool = True):
    """(X, y_adhd, y_sex, folds) of the train-dev children with the blocks of the final model."""
    from src import features
    from src.ensemble import final_blocks
    X = features.load_features(final_blocks(use_connectome=use_connectome, use_chain=False, use_ensemble=False))
    ya, ys = features.get_labels(X.index)
    return X, ya.to_numpy(dtype=int), ys.to_numpy(dtype=int), features.get_folds(X.index)


def final_cv_fn(fast: bool, use_weights: bool = True, threshold: str = "nested", specs=None, model_cls=None):
    """``fn(X, y_adhd, y_sex, folds) -> (fold rows, OOF)``: the frozen final model (no chain, no ensemble) under the
    shared CV loop of src.ensemble. fast=True is B's fast mode (same outer probabilities, lighter inner thresholds)."""
    from src import ensemble
    spec_a, spec_s = specs if specs is not None else ensemble.final_specs()
    assert not ensemble.FINAL_CHOICE["chain"], "final configuration has a chain: this helper assumes none"
    cls = model_cls or ensemble.FinalModel

    def fn(X, ya, ys, folds):
        return ensemble.cross_validate_final(
            X, ya, ys, folds,
            lambda: cls(spec_a, spec_s, use_chain=False, use_weights=use_weights, threshold=threshold, fast=fast))
    return fn


def drop_site_spec(spec):
    """The same spec with the enrol-year, study-site and scan-location columns removed right after BlockSelector
    (the Phase 1 design decision of RECOMMENDED_META; the final model keeps these columns)."""
    from src.data import SITE_COLUMNS, ColumnDropper
    from src.spec import ModelSpec

    def make():
        est = spec.make()
        steps = list(est.steps)
        steps.insert(1, ("drop_site", ColumnDropper(SITE_COLUMNS)))
        return Pipeline(steps)
    return ModelSpec(name=f"{spec.name}-nosite", blocks=list(spec.blocks), make=make,
                     notes=f"{spec.notes}; enrol year, study site and scan location dropped")


def final_specs_nosite():
    from src import ensemble
    a, s = ensemble.final_specs()
    return drop_site_spec(a), drop_site_spec(s)


def fold_table(rows) -> pd.DataFrame:
    return pd.DataFrame(rows)


def mean_sd(df: pd.DataFrame, cols=("f1_adhd", "f1_sex", "score")) -> dict:
    return {c: (float(df[c].mean()), float(df[c].std(ddof=1))) for c in cols}


class Timer:
    def __init__(self):
        self.t0 = time.time()

    @property
    def seconds(self) -> float:
        return time.time() - self.t0


def full_run_seconds() -> float | None:
    """Wall time of the full FINAL reproduction of stage 1 (None if stage 1 has not run)."""
    import json
    p = out("final_check.json")
    return json.loads(p.read_text())["seconds"] if p.exists() else None


def slow_machine() -> bool:
    t = full_run_seconds()
    return t is not None and t > SLOW_SECONDS


def skip_if_done(marker: Path, stage: str) -> bool:
    if marker.exists():
        print(f"[{stage}] output exists ({marker.name}), skipping", flush=True)
        return True
    return False
