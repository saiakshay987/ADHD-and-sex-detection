"""Phase 2b stage 2: E31 on the final model, nested versus joint thresholds (full mode, 2x weights).

Phase 1 definition (E31_joint_threshold.py): rows for the two modes plus a direct check on the tuning data of
every outer fold. The nested side is the stage-1 run (identical model and settings), so only the joint side is
fitted here. The inner out-of-fold probabilities of every outer fold are recorded, and from them the nested and
the joint thresholds and their tuning objective are recomputed.
Verdict: STOP if the joint mean score exceeds the nested mean score by more than 1 SD of the nested per-fold scores.
Writes results/A_phase2b_e31_folds.csv and, last, results/A_phase2b_e31.json.
"""
import json

import numpy as np
import pandas as pd

from experiments.A import final_tools as ft

STAGE = "02 E31 nested vs joint"


def make_recorder(store):
    from src.ensemble import FinalModel

    class Recording(FinalModel):
        def fit(self, X, y_adhd, y_sex):
            super().fit(X, y_adhd, y_sex)
            store.append({"ya": np.asarray(y_adhd, dtype=int), "ys": np.asarray(y_sex, dtype=int),
                          "oof": self.oof_.copy()})
            return self
    return Recording


def main():
    ft.setup()
    marker = ft.out("e31.json")
    if ft.skip_if_done(marker, STAGE):
        return
    from src import ensemble
    from src.imbalance import tune_joint_thresholds, tune_threshold
    from src.metrics import sample_weights, weighted_f1

    nested = pd.read_csv(ft.out("final_check_fold_metrics.csv")).sort_values("fold").reset_index(drop=True)
    X, ya, ys, folds = ft.load_data()
    store, timer = [], ft.Timer()
    fn = ft.final_cv_fn(fast=False, threshold="joint", model_cls=make_recorder(store))
    rows, _ = fn(X, ya, ys, folds)
    seconds = timer.seconds
    joint = pd.DataFrame(rows).sort_values("fold").reset_index(drop=True)
    recs = []
    for k, rec in enumerate(store):
        w = sample_weights(rec["ya"], rec["ys"])
        pa, ps = rec["oof"]["p_adhd"].to_numpy(), rec["oof"]["p_sex"].to_numpy()
        ta, _ = tune_threshold(rec["ya"], pa, w)
        ts, _ = tune_threshold(rec["ys"], ps, w)
        ja, js, best = tune_joint_thresholds(rec["ya"], rec["ys"], pa, ps)
        obj = lambda a, s: (weighted_f1(rec["ya"], (pa >= a).astype(int), w)      # noqa: E731
                            + weighted_f1(rec["ys"], (ps >= s).astype(int), w)) / 2
        recs.append({"fold": k, "t_adhd_nested": ta, "t_sex_nested": ts, "t_adhd_joint": ja, "t_sex_joint": js,
                     "tuning_score_nested": obj(ta, ts), "tuning_score_joint": best,
                     "same_thresholds": (ta, ts) == (ja, js),
                     "same_objective": bool(np.isclose(obj(ta, ts), best, atol=1e-12)),
                     "t_adhd_joint_row": joint["t_adhd"][k], "t_sex_joint_row": joint["t_sex"][k],
                     "t_adhd_nested_row": nested["t_adhd"][k], "t_sex_nested_row": nested["t_sex"][k],
                     "validation_score_nested": nested["score"][k], "validation_score_joint": joint["score"][k],
                     "validation_f1_adhd_nested": nested["f1_adhd"][k], "validation_f1_adhd_joint": joint["f1_adhd"][k],
                     "validation_f1_sex_nested": nested["f1_sex"][k], "validation_f1_sex_joint": joint["f1_sex"][k]})
    chk = pd.DataFrame(recs)
    chk.to_csv(ft.out("e31_folds.csv"), index=False)
    m_n, m_j = float(nested["score"].mean()), float(joint["score"].mean())
    sd_n, sd_j = float(nested["score"].std(ddof=1)), float(joint["score"].std(ddof=1))
    stop = bool(m_j - m_n > sd_n)
    res = {"seconds": seconds, "mode": "full", "mean_nested": m_n, "sd_nested": sd_n, "mean_joint": m_j, "sd_joint": sd_j,
           "diff_joint_minus_nested": m_j - m_n, "stop": stop,
           "folds_same_thresholds": int(chk["same_thresholds"].sum()),
           "folds_same_objective": int(chk["same_objective"].sum()),
           "rows_same_thresholds_and_scores": bool(all(np.allclose(nested[c], joint[c]) for c in ("t_adhd", "t_sex", "score"))),
           "verdict": ("STOP: joint beats nested by more than 1 SD of the nested per-fold scores" if stop else
                       "nested and joint agree (difference below 1 SD)")}
    print(chk.round(4).to_string(index=False))
    print(json.dumps(res, indent=1), flush=True)
    marker.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
