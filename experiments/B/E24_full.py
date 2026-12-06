"""E24-full: lean soft voting over metadata and connectome models (B phase 2, Step 3).

  ADHD  equal-weight soft vote of the top-3 diverse metadata families of results/B_choices.json (lr_l2, tuned et =
        best_adhd_spec, catboost), plus the better fused spec (E19-fused-early / -late) as a 4th member ONLY if
        that fused row beats E19-nochain's ADHD F1 by more than E19-nochain's fold SD.
  Sex   equal-weight soft vote of best_sex_spec() (metadata + tangent connectome) and the top metadata Sex family
        (lr_en = best_meta_sex_spec).
Built on models_sex.LateFusionClassifier (N members, 2x weights routed to every member) through
ensemble.soft_vote_spec. sample_weight='2x', threshold='nested', focus='both'.

    python -m experiments.B.E24_full
"""
from __future__ import annotations

import warnings

from src import ensemble, results
from src.cv import run_cv

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def better_fused():
    """(kind, row) of the better fused ADHD row if it beats E19-nochain by more than its fold SD, else None."""
    base = results.load_rows(["E19-nochain"])[0]
    cands = [(k, r) for k, e in (("early", "E19-fused-early"), ("late", "E19-fused-late"))
             for r in results.load_rows([e])]
    kind, row = max(cands, key=lambda c: c[1]["mean"]["f1_adhd"])
    gain = row["mean"]["f1_adhd"] - base["mean"]["f1_adhd"]
    print(f"best fused ADHD row {row['exp_id']}: gain over E19-nochain {gain:+.4f} (E19-nochain fold SD "
          f"{base['sd']['f1_adhd']:.4f})", flush=True)
    return (kind, row) if gain > base["sd"]["f1_adhd"] else None


def main():
    if results.row_path("E24-full").exists():
        print("[E24-full] row exists, skipping")
        return
    fused = better_fused()
    fused_spec = None
    if fused is not None:
        kind = fused[0]
        fused_spec = ensemble.fused_adhd_spec(kind) if kind == "early" else ensemble.fused_adhd_spec(
            "late", float(results.load_rows(["E19-fused-late"])[0]["specs"]["adhd"]["name"].rsplit("-w", 1)[1]))
    a, s = ensemble.e24_full_specs(n_adhd=3, fused_adhd=fused_spec, n_sex_meta=1)
    desc = ("Lean soft voting: ADHD = vote of lr_l2, tuned et, catboost" +
            (f" + fused {fused[0]}" if fused else " (no fused member: it did not beat E19-nochain by one SD)") +
            "; Sex = vote of best_sex_spec + metadata lr_en (equal weights, 2x, nested)")
    run_cv("E24-full", "B", desc, a, s, focus="both", sample_weight="2x", threshold="nested").summary()


if __name__ == "__main__":
    main()
