"""A9: SHAP (TreeExplainer) of the best tree ADHD spec, fitted per fold on the training rows (2x weights),
explaining that fold's validation children. Mean |SHAP| over folds -> results/B_shap.csv, outputs/figures/B/shap_adhd.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from experiments.B.common import save_choice
from src import cv, features
from src.config import FIG_DIR, RESULTS_DIR
from src.metrics import sample_weights
from src.models_adhd import meta_model_spec

TREE = ["rf", "et", "xgb", "lgbm", "catboost"]

if __name__ == "__main__":
    S = pd.read_csv(RESULTS_DIR / "B_zoo_summary.csv", index_col=0)
    model = S.loc[TREE, "f1_adhd"].idxmax()
    save_choice("shap_tree_model", model)
    print("best tree family for ADHD:", model)
    X = features.load_features(["meta_clean"])
    ya, ys = (s.to_numpy(dtype=int) for s in features.get_labels(X.index))
    folds = features.get_folds(X.index)
    per_fold, rows = [], []
    for tr, va in cv.iter_folds(X.index, folds):
        est = meta_model_spec("adhd", model).fresh()
        est.fit(X.iloc[tr], ya[tr], **cv._weight_params(est, sample_weights(ya[tr], ys[tr])))
        Xt = est[:-1].transform(X.iloc[va])
        sv = shap.TreeExplainer(est.steps[-1][1]).shap_values(Xt)
        sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)
        per_fold.append(pd.Series(np.abs(sv).mean(0), index=Xt.columns))
    M = pd.concat(per_fold, axis=1)
    out = pd.DataFrame({"feature": M.index, "mean_abs_shap": M.mean(1).to_numpy(), "sd_over_folds": M.std(1).to_numpy()})
    out = out.sort_values("mean_abs_shap", ascending=False)
    out["model"] = model
    out.to_csv(RESULTS_DIR / "B_shap.csv", index=False)
    print(out.head(12).round(4).to_string(index=False))
    top = out.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["mean_abs_shap"], xerr=top["sd_over_folds"], color="#4C78A8", ecolor="#999999")
    ax.set_xlabel("mean |SHAP| for P(ADHD); bars: SD over 5 folds")
    ax.set_title(f"ADHD, {model} on metadata: feature importance")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "B" / "shap_adhd.png", dpi=150, bbox_inches="tight")
