"""[A] Small helpers of run_all.ipynb: environment report, re-running the main Table 1 rows into a scratch folder,
the held-out Table 2 from a predictions frame, the equality checks against the saved results, and the run log.

Nothing here changes the frozen model, results/FINAL_CONFIG.json, the thresholds, the folds or the held-out lock: every
output goes to the folder the caller passes (outputs/run_all/ in the notebook), and ``redirect_rows`` points the row
writer of ``src.results`` away from results/rows for the duration of a re-run.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import platform
import runpy
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import results
from src.config import ROOT_DIR

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "catboost", "pyriemann",
            "neuroHarmonize", "joblib", "threadpoolctl", "pyarrow", "matplotlib", "openpyxl", "nbconvert", "ipykernel"]
KEY_PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "pyriemann"]

#: Rows that RERUN_TABLE1 = True recomputes (everything else in Table 1 is loaded from results/rows/).
RERUN_IDS = ["E02-allpos", "E17-lr-median", "E17-lgbm-native", "FINAL"]
#: FINAL was frozen by B on Windows with scikit-learn 1.7.2; ExtraTrees (the ADHD model) gives slightly different trees on
#: this Linux / scikit-learn 1.9.1 machine, which moves the ADHD F1 of a fold by at most 0.008 and the mean project score by
#: about 0.001 (results/A_phase2_summary.md). The Sex side is identical. The re-run FINAL row is accepted inside this band.
PLATFORM_TOLERANCE = {"FINAL": 0.002}


# ------------------------------------------------------------------------------------------------------------------
# environment
# ------------------------------------------------------------------------------------------------------------------
def package_versions(names=PACKAGES) -> dict[str, str]:
    from importlib import metadata
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = "not installed"
    return out


def environment_report() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": __import__("os").cpu_count(),
            "packages": package_versions()}


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT_DIR, capture_output=True, text=True).stdout.strip()


def git_commit() -> str:
    """Short HEAD hash, '+dirty' when tracked files outside outputs/ differ from HEAD."""
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)outputs")
    return git("rev-parse", "--short=10", "HEAD") + ("+dirty" if dirty else "")


def short_hash(path, n: int = 12) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


# ------------------------------------------------------------------------------------------------------------------
# Table 1: re-run the main rows into a scratch folder
# ------------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def redirect_rows(rows_dir, oof_dir):
    """Point src.results (row_path / oof_path, used by save_row, save_oof, load_rows, load_oof) at other folders."""
    old = results.ROWS_DIR, results.OOF_DIR
    results.ROWS_DIR, results.OOF_DIR = Path(rows_dir), Path(oof_dir)
    Path(rows_dir).mkdir(parents=True, exist_ok=True)
    Path(oof_dir).mkdir(parents=True, exist_ok=True)
    try:
        yield
    finally:
        results.ROWS_DIR, results.OOF_DIR = old


def rerun_main_rows(run_dir, ids=RERUN_IDS) -> pd.DataFrame:
    """Recompute the rows ``ids`` with the experiment code that produced them (same folds, same code path) and save
    them under ``run_dir`` (rows_rerun/, oof_rerun/); results/rows is not touched. Returns saved vs rerun means."""
    run_dir = Path(run_dir)
    rerun_rows, rerun_oof = run_dir / "rows_rerun", run_dir / "oof_rerun"
    for d in (rerun_rows, rerun_oof):
        shutil.rmtree(d, ignore_errors=True)
    from experiments.A.common import SETTINGS, meta_row
    ids = list(ids)
    t0 = time.time()
    with redirect_rows(rerun_rows, rerun_oof):
        if "E02-allpos" in ids:
            runpy.run_module("experiments.A.E02_allpos", run_name="__main__")
        e17 = importlib.import_module("experiments.A.E17_missing_values")
        for exp_id, name, model, impute, what in e17.ROWS:          # the family defaults of Phase 1
            if exp_id in ids:
                meta_row(exp_id, f"{name}, metadata, {what}; {SETTINGS}", model=model, impute=impute)
        if "FINAL" in ids:
            from src import ensemble
            ensemble.run_final("FINAL", save=True)
    saved = {r["exp_id"]: r for r in results.load_rows(ids)}
    fresh = {r["exp_id"]: r for r in _load_rows_from(rerun_rows, ids)}
    rows = [{"exp_id": i, "saved_score": saved[i]["mean"]["score"], "rerun_score": fresh[i]["mean"]["score"],
             "diff": fresh[i]["mean"]["score"] - saved[i]["mean"]["score"],
             "sex_f1_equal_3_decimals": round(saved[i]["mean"]["f1_sex"], 3) == round(fresh[i]["mean"]["f1_sex"], 3),
             "tolerance": PLATFORM_TOLERANCE.get(i, 0.0),
             "ok": (round(saved[i]["mean"]["score"], 3) == round(fresh[i]["mean"]["score"], 3)
                    if i not in PLATFORM_TOLERANCE else
                    abs(fresh[i]["mean"]["score"] - saved[i]["mean"]["score"]) <= PLATFORM_TOLERANCE[i]
                    and round(saved[i]["mean"]["f1_sex"], 3) == round(fresh[i]["mean"]["f1_sex"], 3))} for i in ids]
    print(f"re-ran {ids} in {time.time() - t0:.0f} s")
    return pd.DataFrame(rows)


def _load_rows_from(rows_dir, ids):
    with redirect_rows(rows_dir, Path(rows_dir).parent / "oof_rerun"):
        return results.load_rows(ids)


def table1_rows_dir(run_dir, rerun: bool) -> Path:
    """Folder Table 1 is built from: results/rows, or (rerun) a copy of it with the re-run rows swapped in."""
    if not rerun:
        return Path(results.ROWS_DIR)
    d = Path(run_dir) / "rows_table1"
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(results.ROWS_DIR, d)
    for p in (Path(run_dir) / "rows_rerun").glob("*.json"):
        shutil.copy(p, d / p.name)
    return d


# ------------------------------------------------------------------------------------------------------------------
# held-out Table 2 (same metric code as experiments/A/P2C_02_metrics.py)
# ------------------------------------------------------------------------------------------------------------------
TABLE2_DECIMALS = 3


def table2_from_predictions(df: pd.DataFrame, thresholds: dict, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Table 2 from a held-out predictions frame (columns y_adhd, y_sex, p_adhd, p_sex, pred_adhd, pred_sex).

    Same calls as P2C_02_metrics.py: ``score_components`` on the saved hard predictions, ``analysis.bootstrap_ci``
    (1000 resamples, seed 42), the cross-validated FINAL and E02-allpos rows from results/rows. The hard predictions
    are first checked against the frozen thresholds. Columns: project score (with the 95% CI), ADHD F1, Sex F1, ADHD
    accuracy, Sex accuracy, n, the SD over folds of the cross-validated rows, and the held-out confusion matrices as
    counts (adhd_tn, adhd_fp, adhd_fn, adhd_tp and sex_tn, sex_fp, sex_fn, sex_tp; rows true class, columns prediction;
    the positive class is ADHD / female). Numbers are rounded to 3 decimals."""
    from sklearn.metrics import accuracy_score, confusion_matrix
    from src.analysis import bootstrap_ci
    from src.metrics import score_components
    ya, ys, pa, ps = (df[c].to_numpy(dtype=int) for c in ("y_adhd", "y_sex", "pred_adhd", "pred_sex"))
    assert ((df["p_adhd"] >= thresholds["fit_final_t_adhd"]).astype(int) == pa).all(), "ADHD predictions != frozen threshold"
    assert ((df["p_sex"] >= thresholds["fit_final_t_sex"]).astype(int) == ps).all(), "Sex predictions != frozen threshold"
    model = score_components(ya, ys, pa, ps)
    ones_a, ones_s = np.ones_like(ya), np.ones_like(ys)
    base = score_components(ya, ys, ones_a, ones_s)
    ci = bootstrap_ci(ya, ys, pa, ps, n=n_boot, seed=seed)
    cv, allpos = results.load_rows(["FINAL"])[0], results.load_rows(["E02-allpos"])[0]

    def counts(y, p):
        tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
        return int(tn), int(fp), int(fn), int(tp)

    def held(label, sc, yp_a, yp_s, ci_=None):
        r = {"row": label, "project_score": sc["score"], "ci95_lo": ci_["score"]["lo"] if ci_ else np.nan,
             "ci95_hi": ci_["score"]["hi"] if ci_ else np.nan, "f1_adhd": sc["f1_adhd"], "f1_sex": sc["f1_sex"],
             "acc_adhd": accuracy_score(ya, yp_a), "acc_sex": accuracy_score(ys, yp_s), "n": len(df)}
        for tag, (tn, fp, fn, tp) in (("adhd", counts(ya, yp_a)), ("sex", counts(ys, yp_s))):
            r.update({f"{tag}_tn": tn, f"{tag}_fp": fp, f"{tag}_fn": fn, f"{tag}_tp": tp})
        return r

    def cvrow(label, row):
        return {"row": label, "project_score": row["mean"]["score"], "f1_adhd": row["mean"]["f1_adhd"], "f1_sex": row["mean"]["f1_sex"],
                "acc_adhd": row["mean"]["acc_adhd"], "acc_sex": row["mean"]["acc_sex"], "n": 970,
                "sd_project_score": row["sd"]["score"], "sd_f1_adhd": row["sd"]["f1_adhd"], "sd_f1_sex": row["sd"]["f1_sex"],
                "sd_acc_adhd": row["sd"]["acc_adhd"], "sd_acc_sex": row["sd"]["acc_sex"]}
    rows = [held("FINAL, held-out (243 children, scored once)", model, pa, ps, ci),
            cvrow("FINAL, cross-validated (970 train-dev children, 5 folds, mean ± SD)", cv),
            held("All-positive baseline, held-out (every child ADHD and female)", base, ones_a, ones_s),
            cvrow("All-positive baseline, cross-validated (E02-allpos)", allpos)]
    cols = ["row", "project_score", "ci95_lo", "ci95_hi", "f1_adhd", "f1_sex", "acc_adhd", "acc_sex", "n",
            "sd_project_score", "sd_f1_adhd", "sd_f1_sex", "sd_acc_adhd", "sd_acc_sex",
            "adhd_tn", "adhd_fp", "adhd_fn", "adhd_tp", "sex_tn", "sex_fp", "sex_fn", "sex_tp"]
    t = pd.DataFrame(rows).reindex(columns=cols)
    num = [c for c in cols if c not in ("row", "n") and not c.endswith(("_tn", "_fp", "_fn", "_tp"))]
    t[num] = t[num].astype(float).round(TABLE2_DECIMALS)
    count_cols = [c for c in cols if c.endswith(("_tn", "_fp", "_fn", "_tp"))]
    t[count_cols] = t[count_cols].astype("Int64")                  # integers in the CSV, blank for the cross-validated rows
    return t


def table2_markdown(t: pd.DataFrame) -> list[str]:
    """Markdown lines of Table 2 (scores with accuracies, then both held-out confusion matrices with counts)."""
    def f(v):
        return "" if pd.isna(v) else f"{v:.3f}"

    def pm(r, c):
        return f"{f(r[c])} ± {f(r['sd_' + c])}" if "sd_" + c in r and not pd.isna(r.get("sd_" + c)) else f(r[c])
    lines = ["| Row | Project score | 95% CI | ADHD F1 | Sex F1 | ADHD accuracy | Sex accuracy | n |", "|---|---|---|---|---|---|---|---|"]
    for i, r in t.iterrows():
        ci = f"[{f(r['ci95_lo'])}, {f(r['ci95_hi'])}]" if not pd.isna(r["ci95_lo"]) else ""
        name = r["row"].split(" (")[0] if r["row"].startswith("FINAL, held-out") else r["row"]
        score = f"**{f(r['project_score'])}**" if i == 0 else pm(r, "project_score")
        lines.append(f"| {name} | {score} | {ci} | {pm(r, 'f1_adhd')} | {pm(r, 'f1_sex')} | {pm(r, 'acc_adhd')} | {pm(r, 'acc_sex')} | {int(r['n'])} |")
    h = t.iloc[0]
    for tag, title, names in (("adhd", "ADHD_Outcome", ("no ADHD", "ADHD")), ("sex", "Sex_F", ("male", "female"))):
        lines += ["", f"Confusion matrix, {title}, FINAL on the held-out children (counts; rows true class, columns prediction):", "",
                  f"| true \\ predicted | {names[0]} | {names[1]} |", "|---|---|---|",
                  f"| {names[0]} | {int(h[tag + '_tn'])} | {int(h[tag + '_fp'])} |", f"| {names[1]} | {int(h[tag + '_fn'])} | {int(h[tag + '_tp'])} |"]
    return lines


def compare_table2(new: pd.DataFrame, saved_path, decimals: int = 3) -> dict:
    """Equality of the numeric columns of two Table 2 frames to ``decimals`` decimals."""
    old = pd.read_csv(saved_path)
    assert list(old["row"]) == list(new["row"]), "Table 2 rows differ"
    num = [c for c in old.columns if c != "row"]
    diffs = {}
    for c in num:
        a = old[c].to_numpy(dtype=float)
        b = new[c].to_numpy(dtype=float) if c in new else np.full(len(old), np.nan)
        same_nan = np.isnan(a) == np.isnan(b)
        eq = same_nan & (np.isnan(a) | (np.round(a, decimals) == np.round(b, decimals)))
        diffs[c] = bool(eq.all())
    return {"equal_to_3_decimals": all(diffs.values()), "per_column": diffs,
            "max_abs_diff": float(np.nanmax(np.abs(old[num].to_numpy(float) - new.reindex(columns=num).to_numpy(float))))}


def compare_submissions(new: pd.DataFrame, other_path) -> dict:
    """Row-by-row comparison (matched on participant_id) of a submission with another submission file, which is only read."""
    other = pd.read_csv(other_path)
    other["participant_id"] = other["participant_id"].astype(str)
    a, b = new.assign(participant_id=new["participant_id"].astype(str)).set_index("participant_id"), other.set_index("participant_id")
    assert set(a.index) == set(b.index), "the two submissions hold different children"
    b = b.loc[a.index]
    d_adhd, d_sex = a["ADHD_Outcome"] != b["ADHD_Outcome"], a["Sex_F"] != b["Sex_F"]
    return {"n": len(a), "same_order": list(new["participant_id"].astype(str)) == list(other["participant_id"]),
            "adhd_differs": int(d_adhd.sum()), "sex_differs": int(d_sex.sum()),
            "either_differs": int((d_adhd | d_sex).sum()), "both_differ": int((d_adhd & d_sex).sum()),
            "differing_ids_adhd": list(a.index[d_adhd]), "differing_ids_sex": list(a.index[d_sex])}


# ------------------------------------------------------------------------------------------------------------------
# run log
# ------------------------------------------------------------------------------------------------------------------
_PROTECTED: set[Path] = set()


def write_guard(root, protected) -> None:
    """Register the files no output of the notebook may be written to (the lock, the saved held-out predictions, the config, ...)."""
    _PROTECTED.clear()
    _PROTECTED.update((Path(root) / f).resolve() for f in protected)


def assert_writable(path) -> Path:
    """Raise when ``path`` is one of the protected files; returns the path."""
    p = Path(path).resolve()
    if p in _PROTECTED:
        raise PermissionError(f"refusing to write {p}: it is a frozen file")
    return Path(path)


def log_line(wall_seconds: float, heldout_score: float, table1_path, submission_path, seed: int, extra: dict | None = None) -> str:
    v = package_versions(KEY_PACKAGES)
    sub = Path(submission_path)
    sub_rel = str(sub.resolve().relative_to(ROOT_DIR)) if ROOT_DIR in sub.resolve().parents else str(sub)
    return " | ".join([
        time.strftime("%Y-%m-%d %H:%M:%S %z"), f"commit={git_commit()}", f"python={platform.python_version()}",
        "pkgs=" + ",".join(f"{k}={v[k]}" for k in KEY_PACKAGES), f"seed={seed}", f"wall_s={wall_seconds:.0f}",
        f"heldout_score={heldout_score:.3f}", f"table1_sha256_12={short_hash(table1_path)}",
        f"submission_sha256_12={short_hash(submission_path)}", f"submission_file={sub_rel}",
        *[f"{k}={short_hash(p)}" for k, p in (extra or {}).items()]])


def append_run_log(path, line: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(line + "\n")
