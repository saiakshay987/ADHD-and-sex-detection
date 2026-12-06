"""E45-persex: separate ADHD thresholds for children predicted female and predicted male (B phase 2b, Step 3).

The FINAL configuration (best_adhd_spec + best_sex_spec, no chain, 2x weights, nested thresholds, same folds). Per
outer fold, on the inner out-of-fold probabilities of the training rows: the sex threshold as in FINAL; predicted sex =
P(female) >= that threshold; then two ADHD thresholds (predicted-female, predicted-male) maximising the overall weighted
ADHD F1 jointly. The validation rows are routed by their PREDICTED sex. Probabilities and Sex predictions are identical
to FINAL, only pred_adhd changes. Paired per-fold comparison with FINAL: results/B_E45_vs_FINAL.csv.

    C_CACHE_DIR=~/.cache/b_phase2_tangent python -m experiments.B.E45_persex
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src import ensemble, results
from src.config import RESULTS_DIR

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
EXP = "E45-persex"


def compare() -> pd.DataFrame:
    a, b = results.load_rows([EXP])[0], results.load_rows(["FINAL"])[0]
    rows = []
    for fa, fb in zip(a["folds"], b["folds"]):
        rows.append({"fold": fa["fold"], "t_adhd_female": fa["t_adhd_female"], "t_adhd_male": fa["t_adhd_male"],
                     "t_adhd_final": fb["t_adhd"], "f1_adhd_persex": fa["f1_adhd"], "f1_adhd_final": fb["f1_adhd"],
                     "f1_adhd_diff": fa["f1_adhd"] - fb["f1_adhd"], "score_persex": fa["score"],
                     "score_final": fb["score"], "score_diff": fa["score"] - fb["score"]})
    df = pd.DataFrame(rows)
    d = df["f1_adhd_diff"]
    summ = {"fold": "mean", **{c: df[c].mean() for c in df.columns[1:]}}
    summ["fold_sd_final_f1_adhd"] = b["sd"]["f1_adhd"]
    df = pd.concat([df, pd.DataFrame([summ])], ignore_index=True)
    df.to_csv(RESULTS_DIR / "B_E45_vs_FINAL.csv", index=False)
    print(df.round(4).to_string(index=False))
    print(f"mean ADHD F1 difference {d.mean():+.4f} (FINAL fold SD {b['sd']['f1_adhd']:.4f}); folds improved: {(d > 0).sum()} of {len(d)}")
    return df


def main():
    if not results.row_path(EXP).exists():
        desc = ("FINAL configuration with separate ADHD thresholds for children predicted female and predicted male "
                "(predicted sex = P(female) >= sex threshold; both ADHD thresholds tuned jointly on inner OOF, 2x weights)")
        r = ensemble.persex_cv(EXP, desc)
        m, s = r["mean"], r["sd"]
        print(f"{EXP}  ADHD F1 {m['f1_adhd']:.3f} ± {s['f1_adhd']:.3f} | Sex F1 {m['f1_sex']:.3f} ± {s['f1_sex']:.3f} | "
              f"score {m['score']:.3f} ± {s['score']:.3f}")
    compare()


if __name__ == "__main__":
    main()
