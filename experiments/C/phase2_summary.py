"""Writes results/C_phase2_summary.md from the saved rows (E20-*, C-best-sex-recmeta and the
reference rows they are compared with). Run: python -m experiments.C.phase2_summary"""
from __future__ import annotations

from src.config import RESULTS_DIR
from src.results import load_rows

ROWS = ["E20-late", "E20-late-sex", "E20-early", "C-best-sex-recmeta"]
REF = ["E14-best-lr-C0.01", "E23-et", "E22-lr_en", "CONN-tangent-sex", "CONN-tangent-adhd"]


def _rows(ids):
    have = {r["exp_id"]: r for r in load_rows()}
    return [have[i] for i in ids if i in have]


def table(rows) -> str:
    out = ["| Model | ADHD F1 (weighted) | Sex F1 (weighted) | Project score (mean of the two) | ADHD accuracy | Sex accuracy |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        m, s = r["mean"], r["sd"]
        pm = lambda k: f"{m[k]:.3f} ± {s[k]:.3f}"  # noqa: E731
        out.append(f"| {r['exp_id']}: {r['description']} | {pm('f1_adhd')} | {pm('f1_sex')} | {pm('score')} | "
                   f"{m['acc_adhd']:.3f} | {m['acc_sex']:.3f} |")
    return "\n".join(out)


def ms(r, k):
    return r["mean"][k], r["sd"][k]


if __name__ == "__main__":
    import sys
    narrative = sys.stdin.read() if not sys.stdin.isatty() else ""
    text = (f"# Person C, Phase 2 summary: early versus late fusion\n\n"
            "All rows: 5-fold CV on the 970 train-dev children (shared folds), mean ± sample SD over folds, "
            "F1 weighted 2x for female-ADHD children, `sample_weight='2x'`, `threshold='nested'`, owner C. "
            "The held-out set was never loaded.\n\n"
            f"## 1. Table 1 rows (Phase 2)\n\n{table(_rows(ROWS))}\n\n"
            f"Reference rows (Phase 1, owners B and C):\n\n{table(_rows(REF))}\n\n{narrative}")
    (RESULTS_DIR / "C_phase2_summary.md").write_text(text, encoding="utf-8")
    print(text)
