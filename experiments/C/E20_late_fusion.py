"""E20: early versus late fusion of metadata and connectome (Person C, Phase 2).

Rows (all sample_weight='2x', threshold='nested', owner C):
  E20-late      late_fusion_spec('adhd') + late_fusion_spec('sex'): StackingClassifier over B's metadata
                model and C's best_connectome_spec(target), focus='both'
  E20-late-sex  B's best_adhd_spec() + late_fusion_spec('sex'), focus='sex'
  E20-early     single models on metadata + connectome: conn_spec('adhd', 'tangent', 'lr', with_meta=True,
                shrinkage=0.2, C=0.01) + best_sex_spec(), focus='both'

Reduction (recorded in the descriptions): inside late_fusion_spec the tangent reference mean is fitted
once per fit on the rows given to fit() and shared by the 5 stacking folds (unsupervised; outer and
nested-threshold validation rows are never seen).
Run with C_CACHE_DIR set to memoise the tangent fits: python -m experiments.C.E20_late_fusion
"""
from __future__ import annotations

import sys

from experiments.C.common import OWNER, P1, done
from src.cv import run_cv
from src.models_adhd import best_adhd_spec
from src.models_sex import best_sex_spec, conn_spec, late_fusion_spec

RED = ("reduction: tangent reference mean fitted once per stack fit and shared by the 5 stacking folds; "
       "members calibrated with isotonic regression (cv=3, final step)")
EARLY_ADHD = dict(shrinkage=0.2, C=0.01)


def row(exp_id, desc, spec_adhd, spec_sex, focus):
    if done(exp_id):
        print(f"[{exp_id}] already saved, skipped", flush=True)
        return
    run_cv(exp_id, OWNER, desc, spec_adhd, spec_sex, focus=focus, **P1).summary()
    sys.stdout.flush()


def main(which=("E20-late", "E20-late-sex", "E20-early")):
    if "E20-late" in which:
        row("E20-late", "Late fusion, both targets: StackingClassifier(cv=5, LR) over B's metadata model "
            "(best_adhd_spec / best_meta_sex_spec) and best_connectome_spec(target); " + RED,
            late_fusion_spec("adhd"), late_fusion_spec("sex"), "both")
    if "E20-late-sex" in which:
        row("E20-late-sex", "Late fusion for sex only (stack of best_meta_sex_spec and "
            "best_connectome_spec('sex')); ADHD = B's best_adhd_spec; " + RED,
            best_adhd_spec(), late_fusion_spec("sex"), "sex")
    if "E20-early" in which:
        row("E20-early", "Early fusion, both targets: one model on metadata + tangent-space connectome "
            "(a=0.2, LR C=0.01) for ADHD (conn_spec) and best_sex_spec() for sex",
            conn_spec("adhd", "tangent", "lr", with_meta=True, **EARLY_ADHD), best_sex_spec(), "both")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("E20-late", "E20-late-sex", "E20-early"))
