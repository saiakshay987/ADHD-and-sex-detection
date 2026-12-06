"""E19: sex -> ADHD chain (B phase 2, Step 1).

  E19-chain    ADHD = best_adhd_spec()'s ExtraTrees on the metadata plus one extra numeric column, the calibrated
               out-of-fold P(female) of best_sex_spec(); Sex = best_sex_spec() (src/ensemble.py: FinalModel,
               chain_cv; the chain logic and the inner-fold approximation are documented in FinalModel).
  E19-nochain  the identical runner without the chain column. It should reproduce E21-early (same specs, folds,
               2x weights, nested thresholds); the per-fold comparison is written to results/B_E19_vs_E21early.csv.

Both use sample_weight='2x', threshold='nested', focus='both', and the same cached tangent-space fits (set
C_CACHE_DIR to a folder under ~/.cache, never /tmp or the repo). Resumable: existing rows are skipped.

    python -m experiments.B.E19_chain
"""
from __future__ import annotations

import warnings

import pandas as pd

from src import ensemble, results
from src.config import RESULTS_DIR

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROWS = {
    "E19-chain": ("Sex -> ADHD chain: ADHD ExtraTrees on metadata + calibrated OOF P(female) of best_sex_spec "
                  "(2x weights, nested thresholds)", True),
    "E19-nochain": ("Same runner as E19-chain without the chain column: best_adhd_spec + best_sex_spec "
                    "(2x weights, nested thresholds; reproduces E21-early)", False),
}


def compare_with_e21_early() -> pd.DataFrame:
    a, b = results.load_rows(["E19-nochain"])[0], results.load_rows(["E21-early"])[0]
    rows = []
    for fa, fb in zip(a["folds"], b["folds"]):
        rows.append({"fold": fa["fold"], **{f"{k}_nochain": fa[k] for k in ("f1_adhd", "f1_sex", "t_adhd", "t_sex")},
                     **{f"{k}_e21early": fb[k] for k in ("f1_adhd", "f1_sex", "t_adhd", "t_sex")}})
    df = pd.DataFrame(rows)
    for k in ("f1_adhd", "f1_sex", "t_adhd", "t_sex"):
        df[f"{k}_diff"] = df[f"{k}_nochain"] - df[f"{k}_e21early"]
    df.to_csv(RESULTS_DIR / "B_E19_vs_E21early.csv", index=False)
    return df


def main():
    for exp_id, (desc, chain) in ROWS.items():
        if results.row_path(exp_id).exists():
            print(f"[{exp_id}] row exists, skipping", flush=True)
            continue
        print(f"[{exp_id}] {desc}", flush=True)
        r = ensemble.chain_cv(exp_id, desc, use_chain=chain)
        m, s = r["mean"], r["sd"]
        print(f"{exp_id}  ADHD F1 {m['f1_adhd']:.3f} ± {s['f1_adhd']:.3f} | Sex F1 {m['f1_sex']:.3f} ± {s['f1_sex']:.3f}"
              f" | score {m['score']:.3f} ± {s['score']:.3f}", flush=True)
    print(compare_with_e21_early().round(4).to_string())


if __name__ == "__main__":
    main()
