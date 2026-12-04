"""Rebuild every cached STATELESS feature set from data/raw (Step 4).

Usage:  python -m src.build_features [--splits train test] [--only edges_fisherz ...] [--n-jobs -1]

For train (NEW) and test, writes data/processed/<name>_<split>.parquet indexed by participant_id
(edge-sized tables as float32):

  meta_clean          A1-A3: merged metadata, impossible values -> NaN, drop list applied
  labels              (train only) ADHD_Outcome, Sex_F
  edges_raw           E1: the 19,900 raw Pearson edges
  edges_fisherz       E2: arctanh(clip(r, +/-0.999))
  node_stats          E3: 6 statistics x 200 regions
  graph_metrics       E6: thresholded-graph metrics at densities 0.1/0.2/0.3 (parallel)
  eigen_spectrum      E7: top 50 eigenvalues
  partial_corr_edges  E8: approximate partial correlations (shrinkage 0.1)
  edges_subject_z     E9: per-child z-scored edges
  edges_meanreg       E10: per-child mean edge removed

Only stateless (per-child) steps are cached; nothing here is learned across children, so caching
the held-out and test children's features is safe. A manifest with timings is written to
data/processed/manifest.json.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, TARGETS
from src.connectome import (eigen_spectrum, fisher_z, graph_metrics, mean_edge_center, node_stats,
                            partial_corr_edges, subject_zscore)
from src.data import clean_meta, load_raw

EDGE_SETS = {
    "edges_raw": lambda e: e,
    "edges_fisherz": fisher_z,
    "edges_subject_z": subject_zscore,
    "edges_meanreg": mean_edge_center,
    "partial_corr_edges": partial_corr_edges,
}
OTHER_SETS = {
    "node_stats": node_stats,
    "eigen_spectrum": eigen_spectrum,
}
ALL_SETS = ["meta_clean", "labels", *EDGE_SETS, *OTHER_SETS, "graph_metrics"]


def processed_path(name: str, split: str):
    return PROCESSED_DIR / f"{name}_{split}.parquet"


def load_processed(name: str, split: str = "train") -> pd.DataFrame:
    """Read one cached feature set (run python -m src.build_features first)."""
    p = processed_path(name, split)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python -m src.build_features`")
    df = pd.read_parquet(p)
    df.index = df.index.astype(str)
    return df


def _save(df: pd.DataFrame, name: str, split: str, float32: bool, timings: dict, t0: float):
    out = df.astype(np.float32) if float32 else df
    out.index.name = "participant_id"
    out.columns = [str(c) for c in out.columns]
    out.to_parquet(processed_path(name, split))
    timings[f"{name}_{split}"] = round(time.time() - t0, 1)
    print(f"  {name:<20} {str(out.shape):>14}  {timings[f'{name}_{split}']:>7.1f} s", flush=True)


def build(splits=("train", "test"), only=None, n_jobs: int = -1) -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    wanted = set(only or ALL_SETS)
    timings = {}
    t_all = time.time()
    for split in splits:
        print(f"[{split}] reading raw files ...", flush=True)
        t0 = time.time()
        need_edges = bool(wanted - {"meta_clean", "labels"})
        raw = load_raw(split, "new", edges=need_edges, use_cache=False)
        timings[f"load_raw_{split}"] = round(time.time() - t0, 1)
        meta, edges = raw.meta, raw.edges

        if "meta_clean" in wanted:
            t0 = time.time()
            _save(clean_meta(meta.drop(columns=[c for c in TARGETS if c in meta])), "meta_clean",
                  split, False, timings, t0)
        if "labels" in wanted and split == "train":
            t0 = time.time()
            _save(meta[TARGETS], "labels", split, False, timings, t0)

        for name, fn in EDGE_SETS.items():
            if name in wanted:
                t0 = time.time()
                _save(fn(edges), name, split, True, timings, t0)
        for name, fn in OTHER_SETS.items():
            if name in wanted:
                t0 = time.time()
                _save(fn(edges), name, split, True, timings, t0)
        if "graph_metrics" in wanted:
            t0 = time.time()
            gm = graph_metrics(edges, n_jobs=n_jobs)
            print(f"  (graph backend: {gm.attrs.get('backend')})")
            _save(gm, "graph_metrics", split, True, timings, t0)
        del raw, meta, edges
    timings["total"] = round(time.time() - t_all, 1)
    manifest_path = PROCESSED_DIR / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    old.update(timings)
    manifest_path.write_text(json.dumps(old, indent=2))
    print(f"done in {timings['total']} s -> {PROCESSED_DIR}")
    return timings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "test"], choices=["train", "test"])
    ap.add_argument("--only", nargs="+", choices=ALL_SETS, default=None)
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    build(a.splits, a.only, a.n_jobs)


if __name__ == "__main__":
    main()
