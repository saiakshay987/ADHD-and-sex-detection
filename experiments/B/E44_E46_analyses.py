"""E44 sex-specific ADHD models and E46 age-stratified ADHD F1 (analyses, not Table 1 rows).

E44 uses TRUE sex of the children to route them to a girls-only or boys-only model, so it is an analysis only.
Per outer fold: (a) shared model = best ADHD spec fitted on all training rows, threshold from inner 4-fold CV on
those rows; (b) girls model / boys model = same spec fitted on training girls / boys only, threshold from inner
4-fold CV inside that subset. Both are scored on the validation girls and boys, with the project F1 weights.
E46 reads the OOF predictions of the best single-family row and reports ADHD F1 per age bin.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from experiments.B.common import best_family_row, save_choice, spec_for_row
from src import cv, features, results
from src.config import RESULTS_DIR, SEED
from src.features_meta import age_bin
from src.imbalance import tune_threshold
from src.metrics import sample_weights


def tuned_threshold(spec, X, y, w, strat):
    p = np.full(len(y), np.nan)
    for tr, va in StratifiedKFold(4, shuffle=True, random_state=SEED).split(np.zeros(len(y)), strat):
        p[va] = cv._fit_predict(spec, X.iloc[tr], y[tr], X.iloc[va], w[tr])
    return tune_threshold(y, p, w)[0]


def scores(y, pred, w):
    return {"f1_weighted": f1_score(y, pred, sample_weight=w, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0)}


if __name__ == "__main__":
    best = best_family_row()
    save_choice("best_family_row", best)
    spec = spec_for_row(best)
    print("best single-family ADHD row:", best, "->", spec.name)
    X = features.load_features(["meta_clean"])
    ya, ys = (s.to_numpy(dtype=int) for s in features.get_labels(X.index))
    folds = features.get_folds(X.index)
    w_all = sample_weights(ya, ys)
    rec = []
    for tr, va in cv.iter_folds(X.index, folds):
        k = int(folds.loc[X.index[va[0]]])
        t_sh = tuned_threshold(spec, X.iloc[tr], ya[tr], w_all[tr], cv.joint_group(ya[tr], ys[tr]))
        p_sh = cv._fit_predict(spec, X.iloc[tr], ya[tr], X.iloc[va], w_all[tr])
        for name, sex in (("girls", 1), ("boys", 0)):
            mtr, mva = tr[ys[tr] == sex], va[ys[va] == sex]
            t_sp = tuned_threshold(spec, X.iloc[mtr], ya[mtr], w_all[mtr], ya[mtr])
            p_sp = cv._fit_predict(spec, X.iloc[mtr], ya[mtr], X.iloc[mva], w_all[mtr])
            sel = ys[va] == sex
            for model, pred, thr in (("shared", p_sh[sel] >= t_sh, t_sh), ("sex-specific", p_sp >= t_sp, t_sp)):
                rec.append({"fold": k, "group": name, "model": model, "threshold": thr, "n": int(len(mva)),
                            **scores(ya[mva], pred.astype(int), w_all[mva])})
    R = pd.DataFrame(rec)
    out = (R.groupby(["group", "model"]).agg(n=("n", "sum"), f1_weighted=("f1_weighted", "mean"), f1_weighted_sd=("f1_weighted", "std"),
                                              f1=("f1", "mean"), precision=("precision", "mean"), recall=("recall", "mean"),
                                              threshold=("threshold", "mean")).reset_index())
    out.insert(0, "spec", spec.name)
    out.to_csv(RESULTS_DIR / "B_E44.csv", index=False)
    R.to_csv(RESULTS_DIR / "B_E44_folds.csv", index=False)
    print(out.round(3).to_string(index=False))

    # ---- E46 ----
    oof = results.load_oof(best)
    ya_o, _ = features.get_labels(oof.index)
    ya_o = ya_o.loc[oof.index].to_numpy()
    _, ys_o = features.get_labels(oof.index)
    w_o = sample_weights(ya_o, ys_o.loc[oof.index].to_numpy())
    ages = features.load_features(["meta_clean"]).loc[oof.index, "meta_clean__MRI_Track_Age_at_Scan"]
    bins = age_bin(ages).to_numpy()
    e46 = []
    for b in ["<10", "10-13", ">13", "missing"]:
        m = bins == b
        e46.append({"row": best, "age_bin": b, "n": int(m.sum()), "n_adhd": int(ya_o[m].sum()),
                    "adhd_rate": float(ya_o[m].mean()), **scores(ya_o[m], oof["pred_adhd"].to_numpy()[m], w_o[m])})
    E46 = pd.DataFrame(e46)
    E46.to_csv(RESULTS_DIR / "B_E46.csv", index=False)
    print(E46.round(3).to_string(index=False))
