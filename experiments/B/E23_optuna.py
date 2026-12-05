"""E23 nested Optuna tuning. Usage: python -m experiments.B.E23_optuna <family> [<family> ...]

For each outer training split of the shared 5 folds, Optuna (30 trials, TPESampler(seed=SEED)) searches the
family's hyper-parameters separately for each target on an inner 3-fold CV (stratified on the joint group),
maximising the 2x-weighted F1 of that target at its best threshold. The tuned specs are then fitted on the
outer training rows, thresholds are chosen by the harness's nested procedure, and the outer validation fold is
scored. Same family for both targets, 2x weights, nested thresholds (row E23-<family>). Finally the search is
repeated once on all train-dev rows to obtain the parameters of the final model (results/B_params_<family>.json).
"""
import json
import sys
import time

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src import cv, features, results
from src.config import RESULTS_DIR, SEED
from src.imbalance import tune_threshold
from src.metrics import sample_weights
from src.models_adhd import meta_model_spec, suggest_params

N_TRIALS, INNER_CV = 30, 3
optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune(X, y, ya, ys, target, model):
    """Best params for ``target`` on rows X (inner 3-fold CV, weighted F1 at the best threshold)."""
    w = sample_weights(ya, ys)
    splits = list(StratifiedKFold(INNER_CV, shuffle=True, random_state=SEED)
                  .split(np.zeros(len(y)), cv.joint_group(ya, ys)))

    def objective(trial):
        spec = meta_model_spec(target, model, **suggest_params(trial, model))
        p = np.full(len(y), np.nan)
        for tr, va in splits:
            p[va] = cv._fit_predict(spec, X.iloc[tr], y[tr], X.iloc[va], w[tr])
        return tune_threshold(y, p, w)[1]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, n_jobs=1)
    best = {**suggest_params(optuna.trial.FixedTrial(study.best_params), model)}
    return best, float(study.best_value)


def run_family(model):
    X = features.load_features(["meta_clean"])
    ya, ys = (s.to_numpy(dtype=int) for s in features.get_labels(X.index))
    folds = features.get_folds(X.index)
    fold_rows, oof_parts, tuned = [], [], []
    for tr, va in cv.iter_folds(X.index, folds):
        t0 = time.time()
        k = int(folds.loc[X.index[va[0]]])
        X_tr, X_va, w = X.iloc[tr], X.iloc[va], sample_weights(ya[tr], ys[tr])
        pa, fa = tune(X_tr, ya[tr], ya[tr], ys[tr], "adhd", model)
        ps, fs = tune(X_tr, ys[tr], ya[tr], ys[tr], "sex", model)
        spec_a, spec_s = meta_model_spec("adhd", model, **pa), meta_model_spec("sex", model, **ps)
        t_a, t_s = cv._inner_thresholds(spec_a, spec_s, X_tr, ya[tr], ys[tr], w, "nested")
        p_a = cv._fit_predict(spec_a, X_tr, ya[tr], X_va, w)
        p_s = cv._fit_predict(spec_s, X_tr, ys[tr], X_va, w)
        fold_rows.append(results.fold_metrics(ya[va], ys[va], p_a, p_s, t_a, t_s, fit_seconds=time.time() - t0,
                                              fold=k, n_train=len(tr), n_valid=len(va)))
        oof_parts.append(pd.DataFrame({"participant_id": X.index[va], "fold": k, "p_adhd": p_a, "p_sex": p_s,
                                       "pred_adhd": (p_a >= t_a).astype(int), "pred_sex": (p_s >= t_s).astype(int)}))
        tuned.append({"fold": k, "adhd": pa, "sex": ps, "inner_f1_adhd": fa, "inner_f1_sex": fs})
        print(f"[E23-{model}] fold {k}: ADHD F1 {fold_rows[-1]['f1_adhd']:.3f} Sex F1 {fold_rows[-1]['f1_sex']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    oof = pd.concat(oof_parts, ignore_index=True).sort_values("participant_id", ignore_index=True)
    row = results.make_row(
        f"E23-{model}", "B", "both", f"Optuna-tuned {model} on metadata, both targets (nested: 30 trials, inner 3-fold)",
        fold_rows, specs={"adhd": meta_model_spec("adhd", model).describe(), "sex": meta_model_spec("sex", model).describe()},
        settings={"sample_weight": "2x", "threshold": "nested", "inner_splits": cv.INNER_SPLITS, "n_trials": N_TRIALS,
                  "optuna_inner_cv": INNER_CV, "tuned_params_per_fold": tuned, "n_train_dev": len(X)})
    results.save_row(row, overwrite=True)
    results.save_oof(f"E23-{model}", oof, overwrite=True)
    # one more search on all train-dev rows -> parameters for the final model
    full_a, f_a = tune(X, ya, ya, ys, "adhd", model)
    full_s, f_s = tune(X, ys, ya, ys, "sex", model)
    (RESULTS_DIR / f"B_params_{model}.json").write_text(json.dumps(
        {"adhd": full_a, "sex": full_s, "inner_f1": {"adhd": f_a, "sex": f_s}, "n_trials": N_TRIALS}, indent=2) + "\n")
    print(f"[E23-{model}] ADHD F1 {row['mean']['f1_adhd']:.3f}±{row['sd']['f1_adhd']:.3f}  "
          f"Sex F1 {row['mean']['f1_sex']:.3f}±{row['sd']['f1_sex']:.3f}  score {row['mean']['score']:.3f}", flush=True)


if __name__ == "__main__":
    for fam in sys.argv[1:]:
        run_family(fam)
