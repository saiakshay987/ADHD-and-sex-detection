"""E31 (method check): fixed, nested and joint thresholds on the best meta spec -> rows E31-fixed/-nested/-joint.

All three rows use the same spec and 2x weights. Then a direct check of the claim that nested (one threshold
per target) and joint (pair maximising the project score) tuning share the same optimum: the project score
is (F1_adhd(t_a) + F1_sex(t_s)) / 2 and each F1 depends only on its own threshold, so the maximiser over
the grid is the pair of per-target maximisers. Differences can only come from tie-breaking (nested breaks
ties toward 0.5, joint takes the first grid maximum). The check recomputes the inner out-of-fold
probabilities of each outer fold and writes results/A_E31_threshold_check.csv.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from experiments.A.common import best_row, best_specs
from src import cv, features, results
from src.config import INNER_SPLITS, RESULTS_DIR, SEED
from src.cv import run_cv
from src.imbalance import tune_joint_thresholds, tune_threshold
from src.metrics import sample_weights, weighted_f1


def main():
    base = best_row(exclude=("E31-nested",))
    sa, ss = best_specs(base)
    print(f"best meta spec so far: {base['exp_id']} ({base['specs']['adhd']['name']}, "
          f"score {base['mean']['score']:.3f})", flush=True)
    for mode in ("fixed", "nested", "joint"):
        exp_id = f"E31-{mode}"
        if results.row_path(exp_id).exists():
            print(f"[{exp_id}] row exists, skipping")
            continue
        run_cv(exp_id, "A", f"{mode} thresholds, metadata as {base['exp_id']} "
               f"({base['specs']['adhd']['name'].rsplit('-', 1)[0]}); 2x weights, both targets",
               sa, ss, focus="both", sample_weight="2x", threshold=mode).summary()

    # direct check on the tuning data of every outer fold
    X = features.load_features(sa.blocks)
    ya, ys = (v.to_numpy() for v in features.get_labels(X.index))
    folds = features.get_folds(X.index)
    rows = []
    for tr, va in cv.iter_folds(X.index, folds):
        k = int(folds.iloc[va[0]])
        X_tr, ya_tr, ys_tr = X.iloc[tr], ya[tr], ys[tr]
        w = sample_weights(ya_tr, ys_tr)
        p_a, p_s = np.full(len(tr), np.nan), np.full(len(tr), np.nan)
        for itr, iva in StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=SEED).split(
                np.zeros(len(tr)), cv.joint_group(ya_tr, ys_tr)):
            p_a[iva] = cv._fit_predict(sa, X_tr.iloc[itr], ya_tr[itr], X_tr.iloc[iva], w[itr])
            p_s[iva] = cv._fit_predict(ss, X_tr.iloc[itr], ys_tr[itr], X_tr.iloc[iva], w[itr])
        ta, _ = tune_threshold(ya_tr, p_a, w)
        ts, _ = tune_threshold(ys_tr, p_s, w)
        ja, js, best = tune_joint_thresholds(ya_tr, ys_tr, p_a, p_s)
        f = lambda t_a, t_s: (weighted_f1(ya_tr, (p_a >= t_a).astype(int), w)  # noqa: E731
                              + weighted_f1(ys_tr, (p_s >= t_s).astype(int), w)) / 2
        rows.append({"fold": k, "t_adhd_nested": ta, "t_sex_nested": ts, "t_adhd_joint": ja,
                     "t_sex_joint": js, "tuning_score_nested": f(ta, ts), "tuning_score_joint": best,
                     "same_thresholds": (ta, ts) == (ja, js),
                     "same_objective": bool(np.isclose(f(ta, ts), best, atol=1e-12))})
    chk = pd.DataFrame(rows).sort_values("fold")
    rn, rj = (pd.DataFrame(results.load_rows([f"E31-{m}"])[0]["folds"]).sort_values("fold") for m in ("nested", "joint"))
    chk["validation_score_nested"] = rn["score"].to_numpy()
    chk["validation_score_joint"] = rj["score"].to_numpy()
    chk.to_csv(RESULTS_DIR / "A_E31_threshold_check.csv", index=False)
    print(chk.round(4).to_string(index=False))
    print("identical thresholds in", int(chk.same_thresholds.sum()), "of", len(chk), "folds; identical tuning "
          "objective in", int(chk.same_objective.sum()), "of", len(chk))
    rows_t = {m: pd.DataFrame(results.load_rows([f"E31-{m}"])[0]["folds"]).sort_values("fold")
              for m in ("nested", "joint")}
    same = all(np.allclose(rows_t["nested"][c], rows_t["joint"][c]) for c in ("t_adhd", "t_sex", "score"))
    print("E31-nested and E31-joint rows: identical per-fold thresholds and scores:", same)
    print("folds with the Sex_F threshold at the lower grid edge (0.20):",
          int((chk.t_sex_nested <= 0.20 + 1e-9).sum()), "of", len(chk))

if __name__ == "__main__":
    main()
