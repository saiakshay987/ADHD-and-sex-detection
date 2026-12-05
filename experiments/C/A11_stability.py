"""A11: stability selection of Fisher-z edges for sex with the best edge selector (E27-enet: top-5000
ANOVA-F prefilter -> StandardScaler -> elastic-net LR selector, as in that row).

StabilitySelector(resampling='folds', n_resamples=5) is refitted with 5 seeds (5 folds x 5 seeds = 25
selector fits on the train-dev children only; the held-out set is never loaded). Edges selected in at
least 70% of the 25 runs are kept. Saves results/C_stable_edges.csv and outputs/figures/C/A11_stability.png.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator  # noqa: E402
from sklearn.feature_selection import SelectorMixin  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.config import FIG_DIR, RESULTS_DIR  # noqa: E402
from src.connectome import N_REGIONS, parse_edge_names  # noqa: E402
from src.features import BlockSelector, get_labels, load_features  # noqa: E402
from src.selection import StabilitySelector, make_kbest, make_l1_selector  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
THRESHOLD = 0.7


class EnetEdgeSelector(BaseEstimator, SelectorMixin):
    """Prefilter (ANOVA F top-k) -> scale -> elastic-net LR selector, support over all input edges."""

    def __init__(self, prefilter_k=5000, C=0.1, l1_ratio=0.5, max_iter=200):
        self.prefilter_k, self.C, self.l1_ratio, self.max_iter = prefilter_k, C, l1_ratio, max_iter

    def fit(self, X, y):
        X = np.asarray(X)
        pre = make_kbest(self.prefilter_k).fit(X, y)
        idx = np.where(pre.get_support())[0]
        Z = StandardScaler().fit_transform(X[:, idx])
        sel = make_l1_selector("elasticnet", C=self.C, l1_ratio=self.l1_ratio, max_iter=self.max_iter).fit(Z, y)
        self.support_ = np.zeros(X.shape[1], dtype=bool)
        self.support_[idx[sel.get_support()]] = True
        self.n_features_in_ = X.shape[1]
        return self

    def _get_support_mask(self):
        return self.support_


def main():
    X = BlockSelector(["edges_fisherz"]).fit_transform(load_features(["edges_fisherz"]))
    _, ys = get_labels(X.index)
    freqs = []
    for s in SEEDS:
        st = StabilitySelector(EnetEdgeSelector(), n_resamples=5, threshold=THRESHOLD, resampling="folds",
                               seed=s).fit(X, ys.to_numpy())
        freqs.append(np.asarray(st.frequencies_))
        print(f"seed {s}: {int(st.support_.sum())} edges >= {THRESHOLD} within this seed; "
              f"mean edges per run {np.asarray(st.frequencies_).sum():.0f}", flush=True)
    f = np.mean(freqs, 0)
    r, c = parse_edge_names(X.columns)
    # direction: mean Fisher-z difference (girls - boys) on the same children
    diff = X[ys.to_numpy() == 1].mean(0).to_numpy() - X[ys.to_numpy() == 0].mean(0).to_numpy()
    df = pd.DataFrame({"edge": X.columns, "region_a": r, "region_b": c, "frequency": f,
                       "mean_z_girls_minus_boys": diff})
    stable = df[df.frequency >= THRESHOLD].sort_values("frequency", ascending=False)
    stable.to_csv(RESULTS_DIR / "C_stable_edges.csv", index=False)
    deg = np.bincount(np.r_[stable.region_a, stable.region_b], minlength=N_REGIONS)
    print(f"{len(stable)} edges selected in >= {THRESHOLD:.0%} of {5 * len(SEEDS)} runs; "
          f"{(df.frequency > 0).sum()} edges ever selected; mean run size {f.sum():.0f}")
    print("regions with most stable edges:", np.argsort(deg)[::-1][:8].tolist(), np.sort(deg)[::-1][:8].tolist())

    out = FIG_DIR / "C"
    out.mkdir(parents=True, exist_ok=True)
    M = np.zeros((N_REGIONS, N_REGIONS))
    M[r, c] = f
    M = M + M.T
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    im = ax[0].imshow(M, cmap="viridis", vmin=0, vmax=1)
    ax[0].set_title(f"A11: selection frequency per edge (25 runs)\n{len(stable)} edges >= {THRESHOLD:.0%}")
    ax[0].set_xlabel("region")
    ax[0].set_ylabel("region")
    fig.colorbar(im, ax=ax[0], shrink=0.8)
    ax[1].hist(f[f > 0], bins=25, color="0.4")
    ax[1].axvline(THRESHOLD, color="r", ls="--", label=f"threshold {THRESHOLD}")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("selection frequency (edges selected at least once)")
    ax[1].set_ylabel("number of edges")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "A11_stability.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
