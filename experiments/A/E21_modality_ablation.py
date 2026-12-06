"""E21: modality ablation, both targets (sample_weight='2x', threshold='nested', focus='both').

  E21-meta   metadata only: models_adhd.best_adhd_spec() and best_meta_sex_spec()
  E21-conn   connectome only: models_sex.best_connectome_spec('adhd') and ('sex')
  E21-early  metadata + connectome in one model: best_sex_spec() for Sex_F; for ADHD the C early-fusion
             spec named in results/C_phase1_summary.md / C_phase2_summary.md, else best_adhd_spec()
  E21-late   models_sex.average_fusion_spec for both targets (probability average of the metadata model and the
             connectome model, weight 0.5). models_sex.late_fusion_spec is now C's stacking spec = row E20-late;
             run_cv cannot pass the 2x weights through a StackingClassifier (it raises), so it cannot be an E21 row.

Resumable: a row whose results/rows/<id>.json exists is skipped. Run from the repo root:
    python -m experiments.A.E21_modality_ablation [E21-meta E21-conn ...]

The Riemannian tangent fits are slow; set C_CACHE_DIR to a directory to memoise them (the cache key
includes the training rows and labels, so it never shares a fit between different training sets).
"""
from __future__ import annotations

import sys
import warnings

from src import models_adhd, models_sex, results
from src.cv import run_cv

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

SETTINGS = dict(sample_weight="2x", threshold="nested", focus="both")


def early_adhd_spec():
    """ADHD early-fusion spec. Neither C summary names a conn_spec(..., with_meta=True) for ADHD
    (C_phase2_summary.md does not exist yet), so this falls back to best_adhd_spec() as instructed."""
    return models_adhd.best_adhd_spec()


ROWS = {
    "E21-meta": ("Modality ablation, metadata only: best_adhd_spec + best_meta_sex_spec",
                 lambda: (models_adhd.best_adhd_spec(), models_adhd.best_meta_sex_spec())),
    "E21-conn": ("Modality ablation, connectome only: best_connectome_spec for both targets (tangent -> LR)",
                 lambda: (models_sex.best_connectome_spec("adhd"), models_sex.best_connectome_spec("sex"))),
    "E21-early": ("Modality ablation, early fusion: best_sex_spec (meta + tangent) for Sex_F, "
                  "best_adhd_spec for ADHD (no C ADHD early-fusion spec named)",
                  lambda: (early_adhd_spec(), models_sex.best_sex_spec())),
}


def late_row():
    fn = getattr(models_sex, "average_fusion_spec", None)
    if fn is None:
        return None
    return ("Modality ablation, late fusion by probability averaging (models_sex.average_fusion_spec, weight 0.5, "
            "both targets)", lambda: (fn("adhd"), fn("sex")))


def main(ids=None):
    rows = dict(ROWS)
    late = late_row()
    if late is not None:
        rows["E21-late"] = late
    else:
        print("[E21-late] SKIPPED: models_sex.average_fusion_spec does not exist", flush=True)
    for exp_id in (ids or list(rows)):
        if exp_id not in rows:
            print(f"[{exp_id}] unknown or unavailable, skipping", flush=True)
            continue
        if results.row_path(exp_id).exists():
            print(f"[{exp_id}] row exists, skipping", flush=True)
            continue
        desc, make = rows[exp_id]
        a, s = make()
        run_cv(exp_id, "A", desc, a, s, **SETTINGS).summary()


if __name__ == "__main__":
    main(sys.argv[1:] or None)
