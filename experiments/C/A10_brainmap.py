"""A10: brain map of the best linear sex model.

For each of the 5 CV folds the model is fitted on the TRAINING rows only (2x sample weights, as in
its Table 1 row); its connectome coefficients (on standardised features) are mapped back to the
200x200 region matrix. The fold maps are averaged. KMeans clusters (k=7, NetworkSummary 'cluster'
mode) are also fitted per training fold; each fold's clusters are matched to fold 0's by the
Hungarian algorithm on region overlap, and the coefficient matrix is averaged within and between
clusters (7x7). Usage: python -m experiments.C.A10_brainmap <exp_id>  (tangent or enet LR row).
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from experiments.C.configs import P1_CONFIGS, tangent_extra_configs  # noqa: E402
from experiments.C.E14_tangent import best_alpha  # noqa: E402
from src.config import FIG_DIR, RESULTS_DIR  # noqa: E402
from src.connectome import N_REGIONS, NetworkSummary, parse_edge_names  # noqa: E402
from src.cv import iter_folds  # noqa: E402
from src.features import BlockSelector, get_folds, get_labels, load_features  # noqa: E402
from src.metrics import sample_weights  # noqa: E402
from src.models_sex import conn_spec  # noqa: E402

OUT = FIG_DIR / "C"
K = 7


def config(exp_id):
    cfg = dict(P1_CONFIGS)
    cfg.update(tangent_extra_configs(best_alpha()))
    cfg.update({"E27-enet": ("enet", "lr", {"l1_C": 0.1, "l1_ratio": 0.5, "prefilter_k": 5000})})
    return cfg[exp_id]


def coef_matrix(est, rep: str) -> np.ndarray:
    """Connectome coefficients of a fitted conn_spec LR pipeline as a symmetric 200x200 matrix."""
    union, coef = est.named_steps["union"], est.named_steps["model"].coef_.ravel()
    c = coef[union.output_indices_["conn"]]
    conn = union.named_transformers_["conn"]
    M = np.zeros((N_REGIONS, N_REGIONS))
    if rep == "tangent":
        r, k = np.triu_indices(N_REGIONS)
        M[r, k] = c
    elif rep == "enet":
        names = conn.named_steps["scale0"].feature_names_in_
        keep = conn.named_steps["enet"].get_support()
        r, k = parse_edge_names(names[keep])
        M[r, k] = c
    else:
        raise ValueError("brain map supports tangent or enet LR models")
    M = M + np.triu(M, 1).T
    np.fill_diagonal(M, 0.0)
    return M


def net_average(M, labels) -> np.ndarray:
    A = np.zeros((K, K))
    off = ~np.eye(len(M), dtype=bool)
    for a in range(K):
        for b in range(K):
            m = np.outer(labels == a, labels == b) & off
            A[a, b] = M[m].mean() if m.any() else np.nan
    return A


def main(exp_id: str):
    rep, model, params = config(exp_id)
    assert model == "lr"
    spec = conn_spec("sex", rep, model, **params)
    X = load_features(spec.blocks + (["edges_raw"] if "edges_raw" not in spec.blocks else []))
    ya, ys = get_labels(X.index)
    folds = get_folds(X.index)
    mats, nets, labels_all = [], [], []
    ref_labels = None
    for tr, va in iter_folds(X.index, folds):
        est = spec.fresh()
        w = sample_weights(ya.to_numpy()[tr], ys.to_numpy()[tr])
        est.fit(X.iloc[tr], ys.iloc[tr], model__sample_weight=w)
        M = coef_matrix(est, rep)
        edges = BlockSelector(["edges_raw"]).fit_transform(X.iloc[tr])
        lab = NetworkSummary("cluster", n_networks=K).fit(edges).labels_
        if ref_labels is None:
            ref_labels = lab
        else:   # align cluster ids with fold 0
            overlap = np.array([[np.sum((lab == a) & (ref_labels == b)) for b in range(K)] for a in range(K)])
            ri, ci = linear_sum_assignment(-overlap)
            lab = ci[np.argsort(ri)][lab]
        mats.append(M)
        nets.append(net_average(M, lab))
        labels_all.append(lab)
        print(f"fold {len(mats) - 1} done", flush=True)
    Mbar, Nbar = np.mean(mats, 0), np.nanmean(nets, 0)
    fold_r = np.corrcoef([m[np.triu_indices(N_REGIONS, 1)] for m in mats])
    agree = np.mean([np.mean(l == ref_labels) for l in labels_all])
    order = np.argsort(ref_labels, kind="stable")

    OUT.mkdir(parents=True, exist_ok=True)
    v = np.percentile(np.abs(Mbar), 99)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(Mbar[np.ix_(order, order)], cmap="RdBu_r", vmin=-v, vmax=v)
    bounds = np.cumsum(np.bincount(ref_labels, minlength=K))[:-1] - 0.5
    for b in bounds:
        ax.axhline(b, color="k", lw=0.5)
        ax.axvline(b, color="k", lw=0.5)
    ax.set_title(f"{exp_id}: mean LR coefficient (standardised), 5 training folds\n"
                 "regions ordered by fold-0 KMeans clusters (k=7); red = higher -> female")
    ax.set_xlabel("region")
    ax.set_ylabel("region")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "brainmap_sex.png", dpi=150)
    plt.close(fig)

    v = np.nanmax(np.abs(Nbar))
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(Nbar, cmap="RdBu_r", vmin=-v, vmax=v)
    for a in range(K):
        for b in range(K):
            ax.text(b, a, f"{Nbar[a, b] * 1e3:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(K), [f"c{i}" for i in range(K)])
    ax.set_yticks(range(K), [f"c{i}" for i in range(K)])
    ax.set_title(f"{exp_id}: mean coefficient within/between clusters (x1e3)\n"
                 "clusters fitted per training fold, aligned to fold 0")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "brainmap_networks_sex.png", dpi=150)
    plt.close(fig)

    pd.DataFrame(Nbar, index=[f"c{i}" for i in range(K)], columns=[f"c{i}" for i in range(K)]).to_csv(
        RESULTS_DIR / "C_A10_network_coefs.csv")
    upper = fold_r[np.triu_indices(5, 1)]
    print(f"between-fold correlation of coefficient maps: mean {upper.mean():.3f} (min {upper.min():.3f}); "
          f"cluster label agreement with fold 0: {agree:.3f}")
    print("cluster sizes (fold 0):", np.bincount(ref_labels, minlength=K).tolist())


if __name__ == "__main__":
    main(sys.argv[1])
