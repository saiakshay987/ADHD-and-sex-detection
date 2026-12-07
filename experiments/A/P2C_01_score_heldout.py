"""Phase 2c, step 2: the one-time held-out scoring of the frozen final model.

    python -m experiments.A.P2C_01_score_heldout

Fits the final model with ``fit_final()`` (default switches) on the 970 train-dev children. The hard predictions use the
FROZEN thresholds of results/FINAL_CONFIG.json (ADHD 0.50, Sex 0.22), not the thresholds that fit_final tunes on this
machine (ADHD 0.49: the ExtraTrees platform difference to B's Windows / scikit-learn 1.7.2 environment, a flat tuning
surface). Guard, checked BEFORE the held-out children are loaded: the Sex threshold of fit_final must equal 0.22 and its
ADHD threshold must be within 0.02 of 0.50. Then the 243 held-out children are loaded ONCE, results/HOLDOUT_LOCK.txt is
written right after the load, and outputs/heldout_predictions.csv is saved. No metric is computed here
(P2C_02_metrics.py reads the saved file).

Refuses to run if the lock or the predictions file already exists, if the working tree is not clean, or if the
branch is not exp/A-phase2c. ``--dry-run DIR`` replays the same code on the last 243 train-dev children and writes
only into DIR (it never loads the held-out set and never touches results/ or outputs/).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from experiments.A import final_tools as ft

SITE_COL = "meta_clean__Basic_Demos_Study_Site"
BRANCH = "exp/A-phase2c"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args) -> str:
    from src.config import ROOT_DIR
    return subprocess.run(["git", *args], cwd=ROOT_DIR, capture_output=True, text=True).stdout.strip()


def main(dry_dir: str | None = None):
    ft.setup()
    from src import features
    from src.config import HOLDOUT_IDS_PATH, OUTPUT_DIR, RESULTS_DIR, ROOT_DIR
    from src.ensemble import final_blocks, fit_final
    dry = dry_dir is not None
    lock_path = Path(dry_dir) / "HOLDOUT_LOCK.txt" if dry else RESULTS_DIR / "HOLDOUT_LOCK.txt"
    pred_path = Path(dry_dir) / "heldout_predictions.csv" if dry else OUTPUT_DIR / "heldout_predictions.csv"
    cfg_path, ens_path = RESULTS_DIR / "FINAL_CONFIG.json", ROOT_DIR / "src" / "ensemble.py"
    if lock_path.exists() or pred_path.exists():
        sys.exit(f"STOP: {lock_path.name} or {pred_path.name} already exists; the held-out score is computed once.")
    if not dry:
        if git("status", "--porcelain"):
            sys.exit("STOP: the working tree is not clean")
        if git("rev-parse", "--abbrev-ref", "HEAD") != BRANCH:
            sys.exit(f"STOP: not on branch {BRANCH}")
    commit = git("rev-parse", "HEAD")
    cfg = json.loads(cfg_path.read_text())
    frozen = cfg["thresholds"]
    ft.check_disk()

    t0 = time.time()
    X = features.load_features(final_blocks())                       # train-dev children only
    model = fit_final(X=X)                                            # frozen defaults: weights, nested, connectome
    tuned_a, tuned_s = float(model.t_adhd_), float(model.t_sex_)          # tuned here: NOT used for the predictions
    t_a, t_s = float(frozen["fit_final_t_adhd"]), float(frozen["fit_final_t_sex"])     # frozen: used
    print(f"fit_final: {len(X)} children, {time.time() - t0:.0f} s; tuned thresholds on this machine ADHD {tuned_a:.2f}, "
          f"Sex {tuned_s:.2f}; frozen thresholds used ADHD {t_a:.2f}, Sex {t_s:.2f}", flush=True)
    if abs(tuned_s - t_s) > 1e-9 or abs(tuned_a - t_a) > 0.02 + 1e-9:
        sys.exit("STOP: the fitted thresholds are not within the allowed distance of the frozen ones "
                 "(Sex equal, ADHD within 0.02); the held-out set was NOT loaded")

    # ---- the one and only load of the held-out children --------------------------------------------------------
    if dry:
        Xh = X.iloc[-243:]
        ya, ys = features.get_labels(Xh.index)
    else:
        Xh = features.load_holdout(final_blocks(), confirm_final_scoring=True)
        ya, ys = features.get_labels(Xh.index, confirm_final_scoring=True)
        ids = pd.read_csv(HOLDOUT_IDS_PATH).iloc[:, 0].astype(str)
        assert len(Xh) == 243 and set(Xh.index.astype(str)) == set(ids), "held-out frame does not match holdout_ids.csv"
    lock_path.write_text("\n".join([
        "HOLDOUT LOCK: the held-out children were loaded once for the final scoring" + (" (DRY RUN, train-dev rows)" if dry else ""),
        f"timestamp: {time.strftime('%Y-%m-%d %H:%M:%S %z')}",
        f"git_commit: {commit}",
        f"sha256 results/FINAL_CONFIG.json: {sha256(cfg_path)}",
        f"sha256 src/ensemble.py: {sha256(ens_path)}",
        f"sha256 outputs/holdout_ids.csv: {sha256(HOLDOUT_IDS_PATH)}",
        f"frozen_threshold_adhd (used): {t_a:.2f}",
        f"frozen_threshold_sex (used): {t_s:.2f}",
        f"thresholds tuned by fit_final on this machine (not used): ADHD {tuned_a:.2f}, Sex {tuned_s:.2f}",
        "note: the ADHD difference is the ExtraTrees platform difference (B: Windows, scikit-learn 1.7.2; here: Linux, "
        "scikit-learn 1.9.1); the tuning surface is flat (inner-OOF weighted ADHD F1 0.88759 at 0.49 vs 0.88735 at 0.50, "
        "a gap of 0.00024).",
        "note: the final model keeps the site, enrol-year and scan-location columns (as frozen by B); they played no part in "
        "the threshold difference (same features and model in both environments).",
        f"n_heldout_children: {len(Xh)}",
        "final_project_score: pending", ""]))
    out = model.predict(Xh)                                            # probabilities; hard predictions use the frozen thresholds
    out["pred_adhd"] = (out["p_adhd"] >= t_a).astype(int)
    out["pred_sex"] = (out["p_sex"] >= t_s).astype(int)
    df = pd.DataFrame({"participant_id": Xh.index, "y_adhd": ya.loc[Xh.index].to_numpy(),
                       "y_sex": ys.loc[Xh.index].to_numpy(), "p_adhd": out["p_adhd"].to_numpy(),
                       "p_sex": out["p_sex"].to_numpy(), "pred_adhd": out["pred_adhd"].to_numpy(),
                       "pred_sex": out["pred_sex"].to_numpy(),
                       "study_site": Xh[SITE_COL].to_numpy() if SITE_COL in Xh else None})
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(pred_path, index=False)
    print(f"saved {pred_path} ({len(df)} rows); lock written. No metric was computed.", flush=True)


if __name__ == "__main__":
    main(sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--dry-run" else None)
