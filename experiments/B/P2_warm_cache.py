"""Pre-fill the tangent-space cache (C_CACHE_DIR) for the Phase 2 rows, in independent OS processes.

A cold tangent-space fit takes about 4 minutes on this laptop (results/B_phase2_profile.json) and a full row needs
5 outer x (1 + INNER_SPLITS) = 25 of them per label type. The fitted step is memoised by joblib on (rows, labels), so
fitting every needed (training rows, labels) pair once, here, makes the real runs warm. Each fit goes through the
same code path as the real run (spec.fresh().fit on X.iloc[rows]), so the cache keys are the real ones, and the
numbers do not change. Run one process per share, without touching thread settings:

    C_CACHE_DIR=~/.cache/b_phase2_tangent python -m experiments.B.P2_warm_cache <kind> <worker> <n_workers>

kind: sex   best_sex_spec() with the sex labels (E19-chain, E19-nochain, E19-fused-*, E19-sex-late, E24-full, FINAL)
      adhd  fused_adhd_spec('early') with the ADHD labels (E19-fused-early, E19-fused-late, optional vote member)
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from src import cv, ensemble, features, models_sex  # noqa: E402
from src.metrics import sample_weights  # noqa: E402


def tasks(X, ya, ys, folds):
    """Every distinct set of training rows of the outer folds and their inner folds."""
    out = []
    for tr, _ in cv.iter_folds(X.index, folds):
        out.append(tr)
        out.extend(tr[itr] for itr, _ in ensemble._inner_splits(ya[tr], ys[tr]))
    return out


def main(kind: str, worker: int, n_workers: int):
    assert os.environ.get("C_CACHE_DIR"), "set C_CACHE_DIR to a folder under ~/.cache"
    X = features.load_features(["meta_clean", "edges_raw"])
    ya, ys = (s.to_numpy(dtype=int) for s in features.get_labels(X.index))
    folds = features.get_folds(X.index)
    spec, y = (models_sex.best_sex_spec(), ys) if kind == "sex" else (ensemble.fused_adhd_spec("early"), ya)
    todo = tasks(X, ya, ys, folds)
    for i, rows in enumerate(todo):
        if i % n_workers != worker:
            continue
        t0 = time.time()
        est = spec.fresh()
        w = sample_weights(ya[rows], ys[rows])
        est.fit(X.iloc[rows], y[rows], **cv._weight_params(est, w))
        print(f"[{kind} {worker}/{n_workers}] task {i + 1}/{len(todo)} ({len(rows)} rows): {time.time() - t0:.0f} s",
              flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
