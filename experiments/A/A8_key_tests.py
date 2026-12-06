"""A8 key-claim tests: Nadeau-Bengio corrected paired t-tests on per-fold project scores
-> results/A_paired_tests_key.csv.

Each pair is (label, a, b); the difference is a - b (positive: a is better). A pair is skipped, and
recorded as such with the missing id, when a row it needs does not exist yet. "best X" is the saved row
whose id starts with X and which has the highest mean project score. "best single row" for the
E24-full test is the highest-scoring row that is not an ensemble, chain or final-model row (ids starting
E19, E20, E24, E25, FINAL). p_holm is the Holm adjustment over the pairs that were run. Rerun after new rows land.

    python -m experiments.A.A8_key_tests
"""
from __future__ import annotations

import pandas as pd

from experiments.A.A8_paired_tests import holm
from src import results
from src.analysis import corrected_paired_ttest
from src.config import RESULTS_DIR

ENSEMBLE_PREFIXES = ("E19", "E20", "E24", "E25", "FINAL")   # FINAL is the frozen model chosen from these rows


def _best(rows: dict, prefix: str, exclude=()):
    c = [r for i, r in rows.items() if i.startswith(prefix) and i not in exclude]
    return max(c, key=lambda r: r["mean"]["score"])["exp_id"] if c else None


def _best_single(rows: dict):
    c = [r for i, r in rows.items() if not i.startswith(ENSEMBLE_PREFIXES)]
    return max(c, key=lambda r: r["mean"]["score"])["exp_id"]


def pair_list(rows: dict):
    """[(claim, a, b, missing_ids)] with a and b resolved to row ids where possible."""
    have = rows.keys()

    def need(*ids):
        return [i for i in ids if i not in have]

    best10, best13, best14 = _best(rows, "E10"), _best(rows, "E13"), _best(rows, "E14")
    out = [
        ("E10-weights vs E04", "E10-weights", "E04", need("E10-weights", "E04")),
        ("E11-nested vs best E10", "E11-nested", best10, need("E11-nested") + ([] if best10 else ["E10-*"])),
        ("best E13 vs E05", best13, "E05", need("E05") + ([] if best13 else ["E13-*"])),
        ("best E14 vs E05", best14, "E05", need("E05") + ([] if best14 else ["E14-*"])),
        ("best E14 vs best E13", best14, best13, [] if best14 and best13 else ["E14-* or E13-*"]),
        ("E19-chain vs E19-nochain", "E19-chain", "E19-nochain", need("E19-chain", "E19-nochain")),
        ("E20-late vs E20-early", "E20-late", "E20-early", need("E20-late", "E20-early")),
        ("E24-full vs best single row", "E24-full", _best_single(rows), need("E24-full")),
        ("E25-full vs E24-full", "E25-full", "E24-full", need("E25-full", "E24-full")),
        ("E21-early vs E21-meta", "E21-early", "E21-meta", need("E21-early", "E21-meta")),
        ("E21-conn vs E21-meta", "E21-conn", "E21-meta", need("E21-conn", "E21-meta")),
        ("E21-early vs E21-conn", "E21-early", "E21-conn", need("E21-early", "E21-conn")),
        # Phase 2b: late fusion against early fusion, and the frozen final model against the ensemble row and
        # against E21-early (the same two models run through run_cv: this pair only measures harness differences).
        ("E21-late vs E21-early", "E21-late", "E21-early", need("E21-late", "E21-early")),
        ("FINAL vs E24-full", "FINAL", "E24-full", need("FINAL", "E24-full")),
        ("FINAL vs E21-early", "FINAL", "E21-early", need("FINAL", "E21-early")),
    ]
    return out


def main():
    rows = {r["exp_id"]: r for r in results.load_rows()}
    recs = []
    for claim, a, b, missing in pair_list(rows):
        rec = {"claim": claim, "exp_a": a or "", "exp_b": b or "", "status": "skipped" if missing else "run",
               "missing": ";".join(missing)}
        if not missing:
            t = corrected_paired_ttest(a, b)
            sa, sb = rows[a]["settings"], rows[b]["settings"]
            rec.update({k: v for k, v in t.items() if k not in ("exp_a", "exp_b", "metric")})
            rec["settings_a"] = f"{sa['sample_weight']}/{sa['threshold']}"
            rec["settings_b"] = f"{sb['sample_weight']}/{sb['threshold']}"
            rec["same_settings"] = rec["settings_a"] == rec["settings_b"]
        recs.append(rec)
    df = pd.DataFrame(recs)
    ran = df["status"] == "run"
    df["p_holm"] = float("nan")
    df.loc[ran, "p_holm"] = holm(df.loc[ran, "p_value"]).to_numpy()
    df.to_csv(RESULTS_DIR / "A_paired_tests_key.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["claim", "exp_a", "exp_b", "status", "missing", "mean_a", "mean_b", "mean_diff", "p_value", "p_holm"]
    print(df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
