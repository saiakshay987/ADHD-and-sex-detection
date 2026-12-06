"""E19-fused: ADHD fusion specs (B phase 2, Step 2; A's request, item 4).

1. Late-fusion weight, one cheap comparison (no refit): late fusion is w * P(meta ET) + (1 - w) * P(connectome LR),
   and both sub-models are fitted per fold on the same rows with the same 2x weights, so it is exactly the weighted
   mean of the saved out-of-fold probabilities of E21-meta (best_adhd_spec) and E21-conn (best_connectome_spec).
   For each w in {0.5, 0.8, 0.9} (and 1.0 = metadata alone) the ADHD threshold of fold k is tuned on the pooled
   out-of-fold probabilities of the OTHER folds (weighted F1) and applied to fold k. Chosen w: highest mean weighted
   ADHD F1, ties to the larger metadata weight. Written to results/B_E19_late_weight.csv.
2. E19-fused-early  ADHD = fused_adhd_spec('early'), Sex = best_sex_spec(), focus='adhd'.
3. E19-fused-late   ADHD = fused_adhd_spec('late', w), Sex = best_sex_spec(), focus='adhd'.
4. E19-sex-late     Sex = late_fusion_spec('sex') (meta LR C=1 + connectome LR, w=0.5), ADHD = reference_meta_spec,
                    focus='sex'. Needed for the final-model choice (Step 4); E21-late was not run by A.
All rows: sample_weight='2x', threshold='nested'. E20-early / E20-late are C's rows and are not created here.

    python -m experiments.B.E19_fused
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import ensemble, features, models_sex, results
from src.config import RESULTS_DIR
from src.cv import run_cv
from src.imbalance import tune_threshold
from src.metrics import sample_weights, weighted_f1
from src.reference import reference_meta_spec

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
WEIGHTS = (0.5, 0.8, 0.9)
SETTINGS = dict(sample_weight="2x", threshold="nested")


def late_weight_comparison() -> pd.DataFrame:
    meta, conn = results.load_oof("E21-meta"), results.load_oof("E21-conn")
    ya, ys = features.get_labels(meta.index)
    ya, ys = ya.to_numpy(), ys.to_numpy()
    w_all = sample_weights(ya, ys)
    fold = meta["fold"].to_numpy()
    out = []
    for w in (*WEIGHTS, 1.0):
        p = w * meta["p_adhd"].to_numpy() + (1 - w) * conn.loc[meta.index, "p_adhd"].to_numpy()
        f1s = []
        for k in sorted(np.unique(fold)):
            tr, va = fold != k, fold == k
            t = tune_threshold(ya[tr], p[tr], w_all[tr])[0]
            f1s.append(weighted_f1(ya[va], (p[va] >= t).astype(int), w_all[va]))
        out.append({"weight_meta": w, "f1_adhd_mean": np.mean(f1s), "f1_adhd_sd": np.std(f1s, ddof=1),
                    "auc_pooled": roc_auc_score(ya, p)})
    df = pd.DataFrame(out)
    df.to_csv(RESULTS_DIR / "B_E19_late_weight.csv", index=False)
    return df


def chosen_weight(df: pd.DataFrame) -> float:
    cand = df[df["weight_meta"].isin(WEIGHTS)]
    best = cand["f1_adhd_mean"].max()
    return float(cand[np.isclose(cand["f1_adhd_mean"], best)]["weight_meta"].max())


def main(ids=None):
    df = late_weight_comparison()
    w = chosen_weight(df)
    print(df.round(4).to_string(), f"\nchosen late weight (metadata): {w}", flush=True)
    rows = {
        "E19-fused-early": ("ADHD early fusion: metadata + tangent connectome in one logistic regression "
                            "(fused_adhd_spec('early')), Sex best_sex_spec", ensemble.fused_adhd_spec("early"),
                            models_sex.best_sex_spec(), "adhd"),
        "E19-fused-late": (f"ADHD late fusion {w:g} * ExtraTrees(metadata) + {1 - w:g} * connectome LR "
                           f"(fused_adhd_spec('late', {w:g})), Sex best_sex_spec",
                           ensemble.fused_adhd_spec("late", w), models_sex.best_sex_spec(), "adhd"),
        "E19-sex-late": ("Sex late fusion: 0.5 * metadata LR + 0.5 * connectome LR (late_fusion_spec('sex')), "
                         "ADHD reference LightGBM", reference_meta_spec("adhd"), models_sex.late_fusion_spec("sex"),
                         "sex"),
    }
    for exp_id, (desc, a, s, focus) in rows.items():
        if ids and exp_id not in ids:
            continue
        if results.row_path(exp_id).exists():
            print(f"[{exp_id}] row exists, skipping", flush=True)
            continue
        run_cv(exp_id, "B", desc, a, s, focus=focus, **SETTINGS).summary()


if __name__ == "__main__":
    main(sys.argv[1:] or None)
