"""Shared helper for Person A's metadata-preprocessing rows (focus='both', same variant for both targets)."""
from __future__ import annotations

import warnings

from src import results
from src.cv import run_cv
from src.preprocessing import meta_spec

warnings.filterwarnings("ignore", category=UserWarning)


def meta_row(exp_id: str, description: str, *, model: str, impute=None, encode=None, scale=None,
             drop_site: bool = False, sample_weight: str = "2x", threshold: str = "nested",
             wrap=None, overwrite: bool = False):
    """Run one Table 1 row with the same meta_spec variant for ADHD and Sex_F (owner 'A').

    wrap : optional function ModelSpec -> ModelSpec (for example calibration.calibrated).
    P1+ conventions: sample_weight='2x', threshold='nested'.
    """
    if not overwrite and results.row_path(exp_id).exists():
        print(f"[{exp_id}] row exists, skipping", flush=True)
        return None
    specs = [meta_spec(t, model, impute, encode, scale, drop_site) for t in ("adhd", "sex")]
    if wrap is not None:
        specs = [wrap(s) for s in specs]
    res = run_cv(exp_id, "A", description, specs[0], specs[1], focus="both",
                 sample_weight=sample_weight, threshold=threshold, overwrite=overwrite)
    res.summary()
    return res


SETTINGS = "2x weights, nested thresholds, both targets"
