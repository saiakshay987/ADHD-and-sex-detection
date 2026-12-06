"""Step 4 selection rule (B phase 2): pick the final configuration per target from the saved rows.

Candidates (row ids), in simplicity order, no chain < chain < fused < ensemble:
  ADHD  E19-nochain (ExtraTrees on metadata) < E19-chain < E19-fused-early, E19-fused-late < E24-full (ADHD vote)
  Sex   E19-nochain (best_sex_spec) < E19-sex-late (late_fusion_spec('sex')) < E24-full (Sex vote)
Rule: take the best candidate by weighted F1 of that target (ADHD F1 or Sex F1); if a simpler candidate is within one
fold SD of the best (the best row's fold SD), choose the simplest such candidate. Writes
results/B_phase2_choice.json and prints the decision with the numbers.

    python -m experiments.B.FREEZE_select
"""
from __future__ import annotations

import json

from src import results
from src.config import RESULTS_DIR

ADHD = [("et", "E19-nochain"), ("chain", "E19-chain"), ("fused-early", "E19-fused-early"),
        ("fused-late", "E19-fused-late"), ("vote", "E24-full")]
SEX = [("tangent", "E19-nochain"), ("late", "E19-sex-late"), ("vote", "E24-full")]
RANK = {"et": 0, "chain": 1, "fused-early": 2, "fused-late": 2, "vote": 3, "tangent": 0, "late": 1}


def choose(cands, key):
    rows = {e: results.load_rows([e])[0] for _, e in cands if results.row_path(e).exists()}
    table = [(k, e, rows[e]["mean"][key], rows[e]["sd"][key]) for k, e in cands if e in rows]
    best = max(table, key=lambda t: t[2])
    ok = [t for t in table if t[2] >= best[2] - best[3]]
    pick = min(ok, key=lambda t: (RANK[t[0]], -t[2]))
    return {"chosen": pick[0], "row": pick[1], "best": best[0], "best_row": best[1],
            "table": [{"kind": k, "row": e, "mean": m, "sd": s} for k, e, m, s in table],
            "best_mean": best[2], "best_sd": best[3], "threshold_for_simpler": best[2] - best[3]}


def main():
    out = {"adhd": choose(ADHD, "f1_adhd"), "sex": choose(SEX, "f1_sex")}
    (RESULTS_DIR / "B_phase2_choice.json").write_text(json.dumps(out, indent=2) + "\n")
    for t, d in out.items():
        print(f"\n{t.upper()}: chosen {d['chosen']} ({d['row']}); best {d['best']} ({d['best_row']}) "
              f"{d['best_mean']:.4f} ± {d['best_sd']:.4f}; simpler options count if >= {d['threshold_for_simpler']:.4f}")
        for r in d["table"]:
            print(f"   {r['kind']:12s} {r['row']:18s} {r['mean']:.4f} ± {r['sd']:.4f}")


if __name__ == "__main__":
    main()
