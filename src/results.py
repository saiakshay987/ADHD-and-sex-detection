"""[A] Result files: one JSON row and one OOF CSV per experiment, and the Table 1 builder.

``run_cv`` writes through ``make_row`` / ``save_row`` / ``save_oof``. They are public so a custom runner
(stacking with chains, 4-class models, ...) can still produce standard rows::

    folds = [fold_metrics(ya[va], ys[va], p_a, p_s, t_a, t_s, fit_seconds=s) for ...]
    row = make_row("E20", "B", "adhd", "4-class model", folds, specs={...}, settings={...})
    save_row(row); save_oof("E20", oof_df)

Files: results/rows/<exp_id>.json, results/oof/<exp_id>.csv (CSV because *.parquet is gitignored),
results/all_rows.csv (every number of every row) and outputs/table1.csv (formatted Table 1).
"""
from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from src.config import (ALL_ROWS_PATH, ID_COL, N_JOBS, OOF_DIR, ROOT_DIR, ROWS_DIR, SEED, TABLE1_PATH)
from src.metrics import score_components

METRIC_KEYS = ["f1_adhd", "f1_sex", "score", "acc_adhd", "acc_sex", "brier_adhd", "brier_sex",
               "t_adhd", "t_sex", "fit_seconds"]
OOF_COLUMNS = [ID_COL, "fold", "p_adhd", "p_sex", "pred_adhd", "pred_sex"]
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def check_exp_id(exp_id: str) -> str:
    if not isinstance(exp_id, str) or not _ID_RE.match(exp_id):
        raise ValueError(f"bad exp_id {exp_id!r}: use letters, digits, '.', '_' or '-' (e.g. E13-pca100)")
    return exp_id


def row_path(exp_id: str) -> Path:
    return Path(ROWS_DIR) / f"{check_exp_id(exp_id)}.json"


def oof_path(exp_id: str) -> Path:
    return Path(OOF_DIR) / f"{check_exp_id(exp_id)}.csv"


def assert_free(exp_id: str, overwrite: bool = False) -> None:
    """Raise FileExistsError when a row or OOF file for exp_id exists and overwrite is False."""
    if not overwrite:
        for p in (row_path(exp_id), oof_path(exp_id)):
            if p.exists():
                raise FileExistsError(f"{p} exists; pick a new exp_id (variants: E13-pca100) or pass "
                                      "overwrite=True")


def git_info() -> dict:
    """Commit hash of HEAD and whether src/ or experiments/ have uncommitted changes."""
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT_DIR, capture_output=True, text=True, timeout=20)
    try:
        commit = run("rev-parse", "HEAD").stdout.strip() or "unknown"
        dirty = bool(run("status", "--porcelain", "--", "src", "experiments").stdout.strip())
    except Exception:  # git missing or not a repository
        commit, dirty = "unknown", False
    return {"commit": commit, "dirty": dirty}


def fold_metrics(y_adhd, y_sex, p_adhd, p_sex, t_adhd: float = 0.5, t_sex: float = 0.5,
                 fit_seconds: float = 0.0, **extra) -> dict:
    """Metrics of one validation fold from probabilities and thresholds.

    F1 values use the project weights (2 for female-ADHD children); accuracies are unweighted;
    Brier scores are computed on the probabilities.
    """
    y_a, y_s = np.asarray(y_adhd, dtype=int), np.asarray(y_sex, dtype=int)
    p_a, p_s = np.asarray(p_adhd, dtype=float), np.asarray(p_sex, dtype=float)
    sc = score_components(y_a, y_s, p_a, p_s, t_adhd, t_sex)
    return {**extra,
            "f1_adhd": sc["f1_adhd"], "f1_sex": sc["f1_sex"], "score": sc["score"],
            "acc_adhd": float(np.mean((p_a >= t_adhd).astype(int) == y_a)),
            "acc_sex": float(np.mean((p_s >= t_sex).astype(int) == y_s)),
            "brier_adhd": float(brier_score_loss(y_a, p_a)), "brier_sex": float(brier_score_loss(y_s, p_s)),
            "t_adhd": float(t_adhd), "t_sex": float(t_sex), "fit_seconds": float(fit_seconds)}


def make_row(exp_id: str, owner: str, focus: str, description: str, folds: Sequence[dict],
             specs: dict | None = None, settings: dict | None = None) -> dict:
    """Assemble the standard row: identity, specs, settings, git commit, timestamp, per-fold metrics,
    mean and sample SD (ddof=1) over folds. ``folds`` are dicts from ``fold_metrics``."""
    if focus not in ("adhd", "sex", "both"):
        raise ValueError("focus must be 'adhd', 'sex' or 'both'")
    df = pd.DataFrame(list(folds))
    missing = [k for k in METRIC_KEYS if k not in df]
    if missing:
        raise ValueError(f"fold metrics lack {missing}; build them with fold_metrics()")
    return {
        "exp_id": check_exp_id(exp_id), "owner": owner, "focus": focus, "description": description,
        "specs": specs or {},
        "settings": {"seed": SEED, "n_jobs": N_JOBS, "n_folds": len(df), **(settings or {})},
        "git": git_info(), "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "folds": df.to_dict("records"),
        "mean": {k: float(df[k].mean()) for k in METRIC_KEYS},
        "sd": {k: float(df[k].std(ddof=1)) if len(df) > 1 else 0.0 for k in METRIC_KEYS},
    }


def save_row(row: dict, overwrite: bool = False) -> Path:
    """Write results/rows/<exp_id>.json. Refuses to replace an existing row unless overwrite=True."""
    p = row_path(row["exp_id"])
    if p.exists() and not overwrite:
        raise FileExistsError(f"{p} exists; pick a new exp_id or pass overwrite=True")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(row, indent=2) + "\n")
    return p


def save_oof(exp_id: str, oof: pd.DataFrame, overwrite: bool = False) -> Path:
    """Write results/oof/<exp_id>.csv with columns participant_id, fold, p_adhd, p_sex, pred_adhd, pred_sex."""
    p = oof_path(exp_id)
    if p.exists() and not overwrite:
        raise FileExistsError(f"{p} exists; pick a new exp_id or pass overwrite=True")
    oof = oof.reset_index() if oof.index.name == ID_COL else oof
    missing = [c for c in OOF_COLUMNS if c not in oof]
    if missing:
        raise ValueError(f"OOF frame lacks columns {missing}")
    p.parent.mkdir(parents=True, exist_ok=True)
    oof[OOF_COLUMNS].to_csv(p, index=False)
    return p


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def load_rows(exp_ids: Sequence[str] | None = None) -> list[dict]:
    """All saved rows (or the given exp_ids), in natural exp_id order (E2 before E10)."""
    paths = sorted(Path(ROWS_DIR).glob("*.json"), key=lambda p: _natural_key(p.stem))
    rows = [json.loads(p.read_text()) for p in paths]
    if exp_ids is not None:
        by_id = {r["exp_id"]: r for r in rows}
        missing = [e for e in exp_ids if e not in by_id]
        if missing:
            raise KeyError(f"no saved row for {missing}")
        rows = [by_id[e] for e in exp_ids]
    return rows


def load_oof(exp_id: str) -> pd.DataFrame:
    """Out-of-fold probabilities and predictions of one experiment, indexed by participant_id."""
    df = pd.read_csv(oof_path(exp_id))
    df[ID_COL] = df[ID_COL].astype(str)
    return df.set_index(ID_COL)


def _pm(row: dict, key: str) -> str:
    return f"{row['mean'][key]:.3f} ± {row['sd'][key]:.3f}"


def build_table1(exp_ids: Sequence[str] | None = None, path=None, all_rows_path=None) -> pd.DataFrame:
    """Write and return Table 1.

    Columns: Model | ADHD F1 (weighted) | Sex F1 (weighted) | Project score (mean of the two) |
    ADHD accuracy | Sex accuracy. F1s and the project score are mean ± sd over the 5 folds,
    accuracies are means, all with 3 decimals. Also writes results/all_rows.csv with the full numbers.
    """
    path = Path(TABLE1_PATH if path is None else path)
    path = path if path.is_absolute() else ROOT_DIR / path
    all_path = Path(ALL_ROWS_PATH if all_rows_path is None else all_rows_path)
    rows = load_rows(exp_ids)
    table = pd.DataFrame([{
        "Model": f"{r['exp_id']}: {r['description']}",
        "ADHD F1 (weighted)": _pm(r, "f1_adhd"),
        "Sex F1 (weighted)": _pm(r, "f1_sex"),
        "Project score (mean of the two)": _pm(r, "score"),
        "ADHD accuracy": f"{r['mean']['acc_adhd']:.3f}",
        "Sex accuracy": f"{r['mean']['acc_sex']:.3f}",
    } for r in rows], columns=["Model", "ADHD F1 (weighted)", "Sex F1 (weighted)",
                               "Project score (mean of the two)", "ADHD accuracy", "Sex accuracy"])
    full = pd.DataFrame([{
        "exp_id": r["exp_id"], "owner": r["owner"], "focus": r["focus"], "description": r["description"],
        "spec_adhd": r["specs"].get("adhd", {}).get("name", ""),
        "spec_sex": r["specs"].get("sex", {}).get("name", ""),
        "sample_weight": r["settings"].get("sample_weight", ""),
        "threshold": r["settings"].get("threshold", ""),
        "git_commit": r["git"]["commit"], "git_dirty": r["git"]["dirty"], "timestamp": r["timestamp"],
        **{f"{k}_mean": r["mean"][k] for k in METRIC_KEYS},
        **{f"{k}_sd": r["sd"][k] for k in METRIC_KEYS},
    } for r in rows])
    path.parent.mkdir(parents=True, exist_ok=True)
    all_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    full.to_csv(all_path, index=False)
    return table
