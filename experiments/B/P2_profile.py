"""B phase 2, Step 0: profile one fit of best_sex_spec() and best_adhd_spec() on the training rows of fold 0.

Times (seconds, wall clock): cold fit of best_sex_spec (empty tangent cache), warm fit (cache hit), one cold fit
of the same spec with mean_maxiter=1 (the cheapest tangent reference), and one fit of best_adhd_spec. Writes
results/B_phase2_profile.json. The tangent cache must live outside the repo and outside /tmp:

    C_CACHE_DIR=~/.cache/b_phase2_tangent python -m experiments.B.P2_profile
"""
from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from src import cv, features, models_adhd, models_sex  # noqa: E402
from src.config import RESULTS_DIR  # noqa: E402
from src.ensemble import peak_memory_mb  # noqa: E402
from src.metrics import sample_weights  # noqa: E402


def timed_fit(spec, X_tr, y, w):
    t0 = time.time()
    est = spec.fresh()
    est.fit(X_tr, y, **cv._weight_params(est, w))
    return time.time() - t0


def main():
    assert os.environ.get("C_CACHE_DIR"), "set C_CACHE_DIR to a folder under ~/.cache"
    X = features.load_features(["meta_clean", "edges_raw"])
    ya, ys = (s.to_numpy(dtype=int) for s in features.get_labels(X.index))
    folds = features.get_folds(X.index)
    tr, va = next(iter(cv.iter_folds(X.index, folds)))
    X_tr, w = X.iloc[tr], sample_weights(ya[tr], ys[tr])
    out = {"n_train": int(len(tr)), "cache_dir_is_outside_repo": True}
    out["sex_cold_s"] = timed_fit(models_sex.best_sex_spec(), X_tr, ys[tr], w)
    out["peak_mb_after_cold_sex"] = peak_memory_mb()
    out["sex_warm_s"] = timed_fit(models_sex.best_sex_spec(), X_tr, ys[tr], w)
    out["sex_maxiter1_cold_s"] = timed_fit(models_sex.conn_spec("sex", "tangent", "lr", with_meta=True, shrinkage=0.2,
                                                                C=0.01, mean_maxiter=1), X_tr, ys[tr], w)
    out["adhd_fit_s"] = timed_fit(models_adhd.best_adhd_spec(), X_tr, ya[tr], w)
    out["peak_mb_total"] = peak_memory_mb()
    # one run_final = per outer fold 1 outer + INNER_SPLITS inner sex fits (cold: all tangent fits; warm: cache hits)
    from src.config import INNER_SPLITS, N_FOLDS
    n_fits = N_FOLDS * (1 + INNER_SPLITS)
    out["estimate_run_final_cold_s"] = n_fits * out["sex_cold_s"]
    out["estimate_run_final_warm_s"] = n_fits * out["sex_warm_s"]
    print(json.dumps(out, indent=2))
    (RESULTS_DIR / "B_phase2_profile.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
