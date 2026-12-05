"""[A] The fixed reference model for the target an experiment is NOT about.

A person focusing on ADHD pairs their ADHD spec with ``reference_meta_spec('sex')`` and a person
focusing on Sex_F pairs their sex spec with ``reference_meta_spec('adhd')``, so two rows differ only
in the focus target and their Table 1 numbers are comparable.
"""
from __future__ import annotations

from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from src.config import N_JOBS, SEED
from src.features import BlockSelector
from src.preprocessing import make_meta_pipeline
from src.spec import ModelSpec

REFERENCE_BLOCKS = ["meta_clean"]


def _make_reference():
    return Pipeline([
        ("blocks", BlockSelector(REFERENCE_BLOCKS)),
        ("meta", make_meta_pipeline(kind="tree")),            # native NaN, native categoricals
        ("model", LGBMClassifier(random_state=SEED, n_jobs=N_JOBS, deterministic=True,
                                 force_row_wise=True, verbose=-1)),
    ])


def reference_meta_spec(target: str) -> ModelSpec:
    """LightGBM defaults on the cleaned metadata (tree pipeline, native NaN) for 'adhd' or 'sex'."""
    if target not in ("adhd", "sex"):
        raise ValueError("target must be 'adhd' or 'sex'")
    return ModelSpec(name=f"ref-lgbm-meta-{target}", blocks=list(REFERENCE_BLOCKS), make=_make_reference,
                     notes="LightGBM defaults on meta_clean, make_meta_pipeline(kind='tree'), native NaN")
