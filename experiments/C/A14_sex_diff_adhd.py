"""A14: sex differences in ADHD connectivity.

The best linear connectome-only ADHD model (best_connectome_spec('adhd'): tangent space a=0.2 ->
LR C=0.01, row CONN-tangent-adhd) is fitted, within each of the 5 CV TRAINING folds, on girls only and
on boys only (true sex, ADHD label, 2x weights within the subset). Coefficient maps are compared by
correlation. Calibration: the same model fitted on two disjoint random subsets of the training boys,
each the size of the girl subset, gives the correlation expected from sampling noise alone.
Each model is also scored (AUC) on the validation girls and validation boys of the same fold.
Cluster-level averages (KMeans k=7, refitted per fold and aligned to fold 0) give the top networks.
Saves results/C_A14.csv, results/C_A14.md and outputs/figures/C/A14_sex_diff_adhd.png.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from experiments.C.A10_brainmap import K, coef_matrix, net_average  # noqa: E402
from src.config import FIG_DIR, RESULTS_DIR, SEED  # noqa: E402
from src.connectome import N_REGIONS, NetworkSummary  # noqa: E402
from src.cv import iter_folds  # noqa: E402
from src.features import BlockSelector, get_folds, get_labels, load_features  # noqa: E402
from src.metrics import sample_weights  # noqa: E402
from src.models_sex import best_connectome_spec  # noqa: E402

IU = np.triu_indices(N_REGIONS, 1)


def fit_map(spec, X, ya, ys, idx):
    est = spec.fresh()
    est.fit(X.iloc[idx], ya[idx], model__sample_weight=sample_weights(ya[idx], ys[idx]))
    return est, coef_matrix(est, "tangent")


def auc(est, X, y, idx):
    return roc_auc_score(y[idx], est.predict_proba(X.iloc[idx])[:, 1]) if len(np.unique(y[idx])) == 2 else np.nan


def main():
    spec = best_connectome_spec("adhd")
    X = load_features(spec.blocks)
    ya, ys = (s.to_numpy() for s in get_labels(X.index))
    folds = get_folds(X.index)
    rng = np.random.default_rng(SEED)
    rows, net_g, net_b, maps_g, maps_b = [], [], [], [], []
    ref = None
    for k, (tr, va) in enumerate(iter_folds(X.index, folds)):
        g, b = tr[ys[tr] == 1], tr[ys[tr] == 0]
        est_g, Mg = fit_map(spec, X, ya, ys, g)
        est_b, Mb = fit_map(spec, X, ya, ys, b)
        perm = rng.permutation(b)
        b1, b2 = perm[:len(g)], perm[len(g):2 * len(g)]
        _, M1 = fit_map(spec, X, ya, ys, b1)
        _, M2 = fit_map(spec, X, ya, ys, b2)
        vg, vb = va[ys[va] == 1], va[ys[va] == 0]
        lab = NetworkSummary("cluster", n_networks=K).fit(BlockSelector(["edges_raw"]).fit_transform(X.iloc[tr])).labels_
        if ref is None:
            ref = lab
        else:
            ov = np.array([[np.sum((lab == a) & (ref == c)) for c in range(K)] for a in range(K)])
            ri, ci = linear_sum_assignment(-ov)
            lab = ci[np.argsort(ri)][lab]
        net_g.append(net_average(Mg, lab))
        net_b.append(net_average(Mb, lab))
        maps_g.append(Mg)
        maps_b.append(Mb)
        row = {"fold": k, "n_girls_train": len(g), "n_boys_train": len(b),
               "adhd_rate_girls": ya[g].mean(), "adhd_rate_boys": ya[b].mean(),
               "r_girls_vs_boys": np.corrcoef(Mg[IU], Mb[IU])[0, 1],
               "r_boys_half_vs_half": np.corrcoef(M1[IU], M2[IU])[0, 1],
               "auc_girlmodel_on_girls": auc(est_g, X, ya, vg), "auc_girlmodel_on_boys": auc(est_g, X, ya, vb),
               "auc_boymodel_on_girls": auc(est_b, X, ya, vg), "auc_boymodel_on_boys": auc(est_b, X, ya, vb)}
        rows.append(row)
        print({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in row.items()}, flush=True)
    df = pd.DataFrame(rows)
    df.loc["mean"] = df.mean(numeric_only=True)
    df.to_csv(RESULTS_DIR / "C_A14.csv")
    Ng, Nb = np.nanmean(net_g, 0), np.nanmean(net_b, 0)
    r_mean = np.corrcoef(np.mean(maps_g, 0)[IU], np.mean(maps_b, 0)[IU])[0, 1]

    def top(N, n=3):
        iu = np.triu_indices(K)
        order = np.argsort(-np.abs(N[iu]))[:n]
        return [f"c{iu[0][i]}-c{iu[1][i]} ({N[iu][i] * 1e3:+.2f})" for i in order]

    m = df.loc["mean"]
    text = f"""# A14: sex differences in ADHD connectivity (training folds only)

Model: best_connectome_spec('adhd') (tangent space a=0.2 -> LR C=0.01; row CONN-tangent-adhd), fitted
within each of the 5 training folds on girls only (~{m.n_girls_train:.0f} children, ADHD rate
{m.adhd_rate_girls:.2f}) and boys only (~{m.n_boys_train:.0f}, ADHD rate {m.adhd_rate_boys:.2f}).

| quantity (mean over 5 folds) | value |
|---|---|
| correlation of coefficient maps, girls vs boys | {m.r_girls_vs_boys:.3f} |
| same, two disjoint random boy subsets of the girls' size (noise baseline) | {m.r_boys_half_vs_half:.3f} |
| correlation of the fold-averaged maps, girls vs boys | {r_mean:.3f} |
| validation AUC, girl model on girls / boys | {m.auc_girlmodel_on_girls:.3f} / {m.auc_girlmodel_on_boys:.3f} |
| validation AUC, boy model on girls / boys | {m.auc_boymodel_on_girls:.3f} / {m.auc_boymodel_on_boys:.3f} |

Top cluster blocks by |mean coefficient| (x1e3, positive -> ADHD): girls {', '.join(top(Ng))};
boys {', '.join(top(Nb))}.

Interpretation: the girls-vs-boys correlation should be read against the boys-vs-boys baseline of the
same sample size. {'The two are similar, so the data give no evidence that the ADHD connectivity pattern differs by sex beyond sampling noise.' if m.r_girls_vs_boys >= m.r_boys_half_vs_half - 0.02 else 'The girls-vs-boys correlation is lower than the same-size boys baseline, which suggests a sex-specific component in the ADHD connectivity pattern.'} All
validation AUCs are close to 0.5, matching CONN-tangent-adhd (ADHD F1 0.850 = predicting almost
everyone ADHD): the connectome carries little ADHD signal in either sex, so these maps are mostly noise
and the comparison has low power. Clusters are data-driven (no atlas).
"""
    (RESULTS_DIR / "C_A14.md").write_text(text)
    print(text)

    out = FIG_DIR / "C"
    v = max(np.nanmax(np.abs(Ng)), np.nanmax(np.abs(Nb)))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for a, N, t in ((ax[0], Ng, "girls only"), (ax[1], Nb, "boys only")):
        im = a.imshow(N, cmap="RdBu_r", vmin=-v, vmax=v)
        a.set_title(f"ADHD coefficients, {t}\n(cluster means, 5 training folds)")
        a.set_xticks(range(K), [f"c{i}" for i in range(K)])
        a.set_yticks(range(K), [f"c{i}" for i in range(K)])
        fig.colorbar(im, ax=a, shrink=0.8)
    x = np.arange(len(rows))
    ax[2].bar(x - 0.2, df.loc[x, "r_girls_vs_boys"], 0.4, label="girls vs boys")
    ax[2].bar(x + 0.2, df.loc[x, "r_boys_half_vs_half"], 0.4, label="boys vs boys (same n)")
    ax[2].set_xlabel("fold")
    ax[2].set_ylabel("correlation of edge coefficient maps")
    ax[2].legend()
    ax[2].set_title("map similarity vs sampling-noise baseline")
    fig.tight_layout()
    fig.savefig(out / "A14_sex_diff_adhd.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
