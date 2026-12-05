"""[C] Connectome representations (techniques E1-E10).

The connectome CSV stores 19,900 Pearson correlations = the upper triangle of a 200x200
region-by-region matrix. Column names look like ``'12throw_57thcolumn'``; the (row, col) pair is
always parsed from the name, never assumed from the column position.

Technique map
-------------
E1  parse_edge_names, edges_to_matrix, matrix_to_edges ...... STATELESS
E2  FisherZ (arctanh of clipped r) .......................... STATELESS transformer
E3  node_stats (strength, mean, SD, |strength|, +/- strength)  STATELESS (+ NodeStats transformer)
E4  TangentSpaceTransformer (shrinkage + pyriemann) ......... FITTED (reference mean from the training fold)
E5  NetworkSummary ('cluster' KMeans or 'atlas' mapping) .... FITTED
E6  graph_metrics (thresholded graphs, bctpy / networkx) .... STATELESS, parallel, cached
E7  eigen_spectrum (top 50 eigenvalues) ..................... STATELESS
E8  partial_corr_edges (shrink + invert) .................... STATELESS
    ensure_pd, zero_edge_count .............................. STATELESS (data-quality repair / flag)
E9  subject_zscore / SubjectZScorer ......................... STATELESS
E10 mean_edge_center (per child) ............................ STATELESS
    MeanEdgeRegressor (per edge, across children) ........... FITTED
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from threadpoolctl import threadpool_limits

from src.config import SEED

EDGE_NAME_RE = re.compile(r"^(\d+)throw_(\d+)thcolumn$")
N_REGIONS = 200
FISHER_CLIP = 0.999


# ======================================================================================
# E1: edge names <-> matrix
# ======================================================================================
def parse_edge_names(columns: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """E1 (STATELESS). Parse '<r>throw_<c>thcolumn' names into integer (rows, cols) arrays.

    Checks that every name parses, every pair is in the upper triangle (r < c) and no pair repeats.
    """
    rows, cols = np.empty(len(columns), dtype=np.int64), np.empty(len(columns), dtype=np.int64)
    for k, name in enumerate(columns):
        m = EDGE_NAME_RE.match(str(name))
        if m is None:
            raise ValueError(f"cannot parse edge column name {name!r}")
        rows[k], cols[k] = int(m.group(1)), int(m.group(2))
    if not (rows < cols).all():
        raise ValueError("edge names must be upper-triangle pairs (row < col)")
    if len(set(zip(rows.tolist(), cols.tolist()))) != len(rows):
        raise ValueError("duplicated (row, col) pairs in edge names")
    return rows, cols


def edge_names(rows: np.ndarray, cols: np.ndarray) -> list[str]:
    """Inverse of parse_edge_names."""
    return [f"{r}throw_{c}thcolumn" for r, c in zip(rows, cols)]


def n_regions_from(rows: np.ndarray, cols: np.ndarray) -> int:
    n = int(max(rows.max(), cols.max())) + 1
    if len(rows) != n * (n - 1) // 2:
        raise ValueError(f"{len(rows)} edges is not a full upper triangle of a {n}x{n} matrix")
    return n


def _layout(X, edge_columns=None):
    """(values ndarray, rows, cols, names). Names come from the DataFrame or edge_columns.

    If neither is available the canonical np.triu_indices(R, 1) order is used (the order of
    the WiDS files, verified in tests/test_connectome.py).
    """
    if isinstance(X, pd.DataFrame):
        names = list(X.columns)
        vals = X.to_numpy()
    else:
        vals = np.asarray(X)
        names = list(edge_columns) if edge_columns is not None else None
    if vals.ndim == 1:
        vals = vals[None, :]
    if names is None:
        n = int(round((1 + np.sqrt(1 + 8 * vals.shape[1])) / 2))
        r, c = np.triu_indices(n, 1)
        names = edge_names(r, c)
    rows, cols = parse_edge_names(names)
    return vals, rows, cols, names


def edges_to_matrix(edges, rows: np.ndarray | None = None, cols: np.ndarray | None = None,
                    diag: float = 1.0, dtype=np.float64) -> np.ndarray:
    """E1 (STATELESS). (n, E) edges -> (n, R, R) symmetric matrices with the given diagonal.

    ``edges`` may be a DataFrame (names parsed) or an array with explicit rows/cols.
    A single 1-D edge vector returns one (R, R) matrix.
    """
    single = not isinstance(edges, pd.DataFrame) and np.ndim(edges) == 1
    if rows is None or cols is None:
        vals, rows, cols, _ = _layout(edges)
    else:
        vals = np.atleast_2d(np.asarray(edges))
    n = n_regions_from(rows, cols)
    M = np.empty((vals.shape[0], n, n), dtype=dtype)
    M[:, rows, cols] = vals
    M[:, cols, rows] = vals
    idx = np.arange(n)
    M[:, idx, idx] = diag
    return M[0] if single else M


def matrix_to_edges(mats: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """E1 (STATELESS). (n, R, R) or (R, R) matrices -> (n, E) / (E,) edges in (rows, cols) order."""
    mats = np.asarray(mats)
    return mats[..., rows, cols]


def iter_matrix_batches(edges, batch_size: int = 128, diag: float = 1.0, dtype=np.float64):
    """Yield (start, matrices) batches so all children never sit in memory as 200x200 at once."""
    vals, rows, cols, _ = _layout(edges)
    for s in range(0, len(vals), batch_size):
        yield s, edges_to_matrix(vals[s:s + batch_size], rows, cols, diag=diag, dtype=dtype)


class _Stateless(BaseEstimator, TransformerMixin):
    """Base for stateless transformers: fit only records the input width/names."""

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = np.shape(X)[1]
        return self


# ======================================================================================
# E2: Fisher z
# ======================================================================================
def fisher_z(edges, clip: float = FISHER_CLIP):
    """E2 (STATELESS). arctanh(clip(r, -clip, clip)); keeps DataFrame index/columns."""
    if isinstance(edges, pd.DataFrame):
        return pd.DataFrame(np.arctanh(np.clip(edges.to_numpy(), -clip, clip)),
                            index=edges.index, columns=edges.columns)
    return np.arctanh(np.clip(np.asarray(edges), -clip, clip))


class FisherZ(_Stateless):
    """E2 (STATELESS). Fisher r-to-z transform, arctanh(clip(x, -0.999, 0.999)), as a transformer."""

    def __init__(self, clip: float = FISHER_CLIP):
        self.clip = clip

    def transform(self, X):
        return fisher_z(X, self.clip)

    def get_feature_names_out(self, input_features=None):
        return getattr(self, "feature_names_in_", input_features)


# ======================================================================================
# E3: node statistics
# ======================================================================================
NODE_STAT_NAMES = ["strength", "mean", "sd", "abs_strength", "pos_strength", "neg_strength"]


def node_stats(edges, batch_size: int = 128) -> pd.DataFrame:
    """E3 (STATELESS). Per-region statistics of each child's connectivity row (diagonal excluded).

    For every region r: strength = sum_j C_rj, mean = strength / (R-1), sd = SD of C_r.,
    abs_strength = sum |C_rj|, pos_strength = sum of positive C_rj, neg_strength = sum of
    negative C_rj. Columns: '<stat>_r<region:03d>' (6 x R columns).
    """
    vals, rows, cols, _ = _layout(edges)
    n = n_regions_from(rows, cols)
    out = np.empty((len(vals), len(NODE_STAT_NAMES), n))
    off = ~np.eye(n, dtype=bool)
    for s, M in iter_matrix_batches(edges, batch_size, diag=0.0):
        Mo = M[:, off].reshape(len(M), n, n - 1)  # drop diagonal, rows stay regions
        out[s:s + len(M), 0] = Mo.sum(-1)
        out[s:s + len(M), 1] = Mo.mean(-1)
        out[s:s + len(M), 2] = Mo.std(-1)
        out[s:s + len(M), 3] = np.abs(Mo).sum(-1)
        out[s:s + len(M), 4] = np.clip(Mo, 0, None).sum(-1)
        out[s:s + len(M), 5] = np.clip(Mo, None, 0).sum(-1)
    names = [f"{st}_r{r:03d}" for st in NODE_STAT_NAMES for r in range(n)]
    index = edges.index if isinstance(edges, pd.DataFrame) else None
    return pd.DataFrame(out.reshape(len(vals), -1), index=index, columns=names)


class NodeStats(_Stateless):
    """E3 (STATELESS). Transformer wrapper around node_stats()."""

    def transform(self, X):
        return node_stats(X)

    def get_feature_names_out(self, input_features=None):
        n = N_REGIONS if input_features is None else n_regions_from(*parse_edge_names(input_features))
        return np.asarray([f"{st}_r{r:03d}" for st in NODE_STAT_NAMES for r in range(n)], dtype=object)


# ======================================================================================
# E4: tangent space
# ======================================================================================
def shrink(mats: np.ndarray, alpha: float) -> np.ndarray:
    """(1 - alpha) * C + alpha * I, applied to each matrix (makes valid correlation matrices PD)."""
    n = mats.shape[-1]
    return (1.0 - alpha) * mats + alpha * np.eye(n)


PD_FLOOR = 1e-3


def ensure_pd(mats: np.ndarray, floor: float = PD_FLOOR) -> np.ndarray:
    """STATELESS per child. Repair matrices whose smallest eigenvalue is below ``floor``.

    A few children (4 in train, 4 in test) have blocks of edges stored as exactly 0, probably
    missing signal. In test these matrices are not valid correlation matrices (eigenvalues down to
    about -36), so shrinkage alone cannot make them positive-definite. For those matrices only:
    eigenvalues are clipped to ``floor`` and the result is rescaled to unit diagonal (a simple
    nearest-correlation projection). Matrices already above the floor are returned unchanged.
    """
    single = mats.ndim == 2
    M = mats[None] if single else mats.copy()
    lam_min = np.linalg.eigvalsh(M)[:, 0]
    for i in np.where(lam_min < floor)[0]:
        w, V = np.linalg.eigh(M[i])
        A = (V * np.clip(w, floor, None)) @ V.T
        d = np.sqrt(np.diag(A))
        M[i] = A / np.outer(d, d)
    return M[0] if single else M


def zero_edge_count(edges) -> pd.Series:
    """Number of edges stored as exactly 0 per child (data-quality flag; 0 for almost everyone)."""
    vals, *_ = _layout(edges)
    index = edges.index if isinstance(edges, pd.DataFrame) else None
    return pd.Series((vals == 0).sum(1), index=index, name="n_zero_edges")


class TangentSpaceTransformer(BaseEstimator, TransformerMixin):
    """E4 (FITTED). Riemannian tangent-space projection of the connectivity matrices.

    Each child's matrix C (diagonal 1) is shrunk toward identity, (1-a)C + aI with a = shrinkage,
    so it is positive-definite (matrices that are still not PD, e.g. test children with blocks of
    zero edges, are repaired by ensure_pd). ``fit`` learns the reference point (Riemannian mean for
    metric='riemann') from the TRAINING rows only via pyriemann's TangentSpace; ``transform``
    projects any child onto that tangent plane and returns the upper-triangle (incl. diagonal)
    vector, R(R+1)/2 features.

    Speed option (metric='riemann' only): ``mean_init='logeuclid'`` starts the Riemannian-mean
    iteration from the closed-form log-Euclidean mean and ``mean_maxiter`` caps the iterations.
    On a training fold, 3 / 5 iterations from that start land within Riemannian distance ~0.08 /
    ~0.004 of the fully converged mean (a child is typically ~14 from it) at about 1/3 / 1/2 of
    the cost; conn_spec uses 3. The
    defaults (None) keep pyriemann's own estimate (Euclidean start, up to 50 iterations).
    """

    def __init__(self, shrinkage: float = 0.1, metric: str = "riemann", pd_floor: float = PD_FLOOR,
                 edge_columns=None, mean_init: str | None = None, mean_maxiter: int | None = None):
        self.shrinkage = shrinkage
        self.metric = metric
        self.pd_floor = pd_floor
        self.edge_columns = edge_columns
        self.mean_init = mean_init
        self.mean_maxiter = mean_maxiter

    def _mats(self, X):
        vals, rows, cols, _ = _layout(X, self.edge_columns)
        C = shrink(edges_to_matrix(vals, rows, cols, diag=1.0), self.shrinkage)
        return ensure_pd(C, self.pd_floor)  # only changes the few invalid (non-PD) matrices

    def fit(self, X, y=None):
        self._fit_mats(X, self._mats(X))
        return self

    def _fit_mats(self, X, C):
        from pyriemann.tangentspace import TangentSpace
        self.n_features_in_ = np.shape(X)[1]
        custom = self.metric == "riemann" and (self.mean_init is not None or self.mean_maxiter is not None)
        if custom:
            import warnings
            from pyriemann.utils.mean import mean_logeuclid, mean_riemann
            init = mean_logeuclid(C) if self.mean_init == "logeuclid" else None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")      # "Convergence not reached" when capped
                ref = mean_riemann(C, init=init, maxiter=self.mean_maxiter or 50)
            ts = TangentSpace(metric=self.metric)
            ts._metric_mean, ts._metric_map = "riemann", "riemann"
            ts.reference_ = ref
            self.ts_ = ts
        else:
            self.ts_ = TangentSpace(metric=self.metric).fit(C)
        self.reference_ = self.ts_.reference_
        self.n_regions_ = C.shape[-1]
        return self

    def fit_transform(self, X, y=None, **fit_params):
        C = self._mats(X)
        self._fit_mats(X, C)
        return self.ts_.transform(C)

    def transform(self, X):
        return self.ts_.transform(self._mats(X))

    def get_feature_names_out(self, input_features=None):
        r, c = np.triu_indices(self.n_regions_)
        return np.asarray([f"ts_{i}_{j}" for i, j in zip(r, c)], dtype=object)


# ======================================================================================
# E5: network summaries
# ======================================================================================
class NetworkSummary(BaseEstimator, TransformerMixin):
    """E5. Mean connectivity within each network and between each pair of networks.

    mode='cluster' (default, FITTED): KMeans(k=n_networks, random_state=SEED) groups regions by
        their mean connectivity profile (row of the training-fold mean matrix, Fisher z). Learned in
        fit() from the training rows only.
    mode='atlas' (stateless once given): ``network_map`` is a length-R array of network labels.
        OFF by default. NOTE: atlas labels are external data; they need the professor's approval
        before use, since the course rules do not allow external data.

    Output: k within-network means + k(k-1)/2 between-network means (Fisher z averaged).
    """

    def __init__(self, mode: str = "cluster", n_networks: int = 7, network_map=None,
                 random_state: int = SEED, edge_columns=None):
        self.mode = mode
        self.n_networks = n_networks
        self.network_map = network_map
        self.random_state = random_state
        self.edge_columns = edge_columns

    def fit(self, X, y=None):
        vals, rows, cols, _ = _layout(X, self.edge_columns)
        self.n_features_in_ = vals.shape[1]
        self.rows_, self.cols_ = rows, cols
        n = n_regions_from(rows, cols)
        if self.mode == "atlas":
            if self.network_map is None:
                raise ValueError("mode='atlas' needs network_map (requires approval: external data)")
            labels = np.asarray(self.network_map)
            if len(labels) != n:
                raise ValueError(f"network_map has {len(labels)} entries, expected {n}")
        elif self.mode == "cluster":
            from sklearn.cluster import KMeans
            mean_mat = edges_to_matrix(fisher_z(vals).mean(0), rows, cols, diag=0.0)
            # One thread: multi-threaded KMeans reductions are not bit-reproducible across
            # separate fits, which changed inertia_ in the last digit (determinism fix).
            with threadpool_limits(limits=1):
                km = KMeans(self.n_networks, n_init=10, random_state=self.random_state).fit(mean_mat)
            labels = km.labels_
            self.kmeans_ = km
        else:
            raise ValueError("mode must be 'cluster' or 'atlas'")
        _, self.labels_ = np.unique(labels, return_inverse=True)
        self.networks_ = np.unique(self.labels_)
        la, lb = self.labels_[rows], self.labels_[cols]
        self.blocks_, self.block_names_ = [], []
        for i, a in enumerate(self.networks_):
            for b in self.networks_[i:]:
                mask = ((la == a) & (lb == b)) | ((la == b) & (lb == a))
                if mask.any():
                    self.blocks_.append(np.where(mask)[0])
                    self.block_names_.append(f"net{a}_within" if a == b else f"net{a}_net{b}")
        return self

    def transform(self, X):
        vals, rows, cols, _ = _layout(X, self.edge_columns)
        if not (np.array_equal(rows, self.rows_) and np.array_equal(cols, self.cols_)):
            raise ValueError("edge order differs from fit")
        z = fisher_z(vals)
        out = np.column_stack([z[:, idx].mean(1) for idx in self.blocks_])
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(out, index=X.index, columns=self.block_names_)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.block_names_, dtype=object)


# ======================================================================================
# E6: graph metrics
# ======================================================================================
GRAPH_DENSITIES = (0.1, 0.2, 0.3)


def threshold_proportional(C: np.ndarray, density: float) -> np.ndarray:
    """Keep the strongest (largest positive) ``density`` fraction of off-diagonal weights."""
    W = C.copy()
    np.fill_diagonal(W, 0.0)
    iu = np.triu_indices_from(W, 1)
    w = W[iu]
    k = int(round(density * len(w)))
    keep = np.zeros(len(w), dtype=bool)
    keep[np.argsort(w)[::-1][:k]] = True
    keep &= w > 0  # negative weights are never kept as graph edges
    out = np.zeros_like(W)
    out[iu[0][keep], iu[1][keep]] = w[keep]
    return out + out.T


def global_efficiency_wei(W: np.ndarray) -> float:
    """Weighted global efficiency (length = 1/weight), same definition as bct.efficiency_wei."""
    from scipy.sparse.csgraph import shortest_path
    L = np.zeros_like(W)
    nz = W > 0
    L[nz] = 1.0 / W[nz]
    D = shortest_path(L, method="D", directed=False)
    n = len(W)
    off = ~np.eye(n, dtype=bool)
    with np.errstate(divide="ignore"):
        inv = 1.0 / D[off]
    return float(inv.mean())


def participation_coefficient(W: np.ndarray, ci: np.ndarray) -> np.ndarray:
    """Participation coefficient per node: 1 - sum_m (k_im / k_i)^2 (0 for isolated nodes)."""
    k = W.sum(1)
    _, ci = np.unique(ci, return_inverse=True)
    Kc = np.zeros((len(W), ci.max() + 1))
    for m in range(ci.max() + 1):
        Kc[:, m] = W[:, ci == m].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = 1.0 - ((Kc / k[:, None]) ** 2).sum(1)
    P[k == 0] = 0.0
    return P


def _graph_backend() -> str:
    try:
        import bct  # noqa: F401
        return "bct"
    except ImportError:
        return "networkx"


def _clustering_and_modules(W: np.ndarray, seed: int, backend: str):
    if backend == "bct":
        import bct
        clust = bct.clustering_coef_wu(W)
        # bct.modularity_und crashes with numpy>=2 (ragged-array bug in ls2ci), so the
        # Louvain algorithm with a fixed seed is used: deterministic and fast.
        ci, q = bct.community_louvain(W, seed=seed)
        return clust, np.asarray(ci), float(q)
    import networkx as nx
    G = nx.from_numpy_array(W)
    cd = nx.clustering(G, weight="weight")
    clust = np.array([cd[i] for i in range(len(W))])
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    ci = np.zeros(len(W), dtype=int)
    for m, nodes in enumerate(comms):
        ci[list(nodes)] = m
    q = nx.community.modularity(G, comms, weight="weight")
    return clust, ci, float(q)


def _graph_one(edge_vec, rows, cols, densities, seed, backend, node_level):
    C = edges_to_matrix(edge_vec, rows, cols, diag=0.0)
    feats = {}
    for d in densities:
        W = threshold_proportional(C, d)
        clust, ci, q = _clustering_and_modules(W, seed, backend)
        part = participation_coefficient(W, ci)
        p = f"g{d:.1f}_"
        feats[p + "clustering_mean"] = clust.mean()
        feats[p + "efficiency"] = global_efficiency_wei(W)
        feats[p + "modularity"] = q
        feats[p + "n_modules"] = len(np.unique(ci))
        feats[p + "participation_mean"] = part.mean()
        feats[p + "participation_sd"] = part.std()
        if node_level:
            feats.update({f"{p}clust_r{r:03d}": v for r, v in enumerate(clust)})
            feats.update({f"{p}part_r{r:03d}": v for r, v in enumerate(part)})
    return feats


def graph_metrics(edges, densities: Sequence[float] = GRAPH_DENSITIES, node_level: bool = True,
                  n_jobs: int = -1, seed: int = SEED, cache_path=None, verbose: int = 0) -> pd.DataFrame:
    """E6 (STATELESS). Graph metrics on proportionally thresholded matrices, per child.

    For each density d: the strongest d fraction of positive weights is kept (weighted graph).
    Global features: mean clustering coefficient, weighted global efficiency, Louvain modularity
    (seeded), number of modules, mean/SD participation coefficient; with node_level=True also
    the clustering and participation coefficient of every region.
    Backend: bctpy (clustering_coef_wu, community_louvain), falling back to networkx. Global
    efficiency uses scipy shortest paths (same value as bct.efficiency_wei, ~30x faster).
    Runs in parallel with joblib; if cache_path exists it is read instead (parquet).
    """
    from pathlib import Path
    if cache_path is not None and Path(cache_path).exists():
        return pd.read_parquet(cache_path)
    vals, rows, cols, _ = _layout(edges)
    backend = _graph_backend()
    res = Parallel(n_jobs=n_jobs, verbose=verbose, batch_size=8)(
        delayed(_graph_one)(vals[i], rows, cols, tuple(densities), seed, backend, node_level)
        for i in range(len(vals)))
    out = pd.DataFrame(res, index=edges.index if isinstance(edges, pd.DataFrame) else None)
    out.attrs["backend"] = backend
    if cache_path is not None:
        out.to_parquet(cache_path)
    return out


# ======================================================================================
# E7: eigenvalue spectrum
# ======================================================================================
def eigen_spectrum(edges, k: int = 50, batch_size: int = 128) -> pd.DataFrame:
    """E7 (STATELESS). The k largest eigenvalues of each child's matrix (diagonal 1), descending."""
    vals, *_ = _layout(edges)
    out = np.empty((len(vals), k))
    for s, M in iter_matrix_batches(edges, batch_size, diag=1.0):
        ev = np.linalg.eigvalsh(M)          # ascending
        out[s:s + len(M)] = ev[:, ::-1][:, :k]
    index = edges.index if isinstance(edges, pd.DataFrame) else None
    return pd.DataFrame(out, index=index, columns=[f"eig_{i:02d}" for i in range(k)])


def min_eigenvalues(edges, batch_size: int = 128) -> np.ndarray:
    """Smallest eigenvalue of each child's matrix (diagonal 1); > 0 means positive-definite."""
    vals, *_ = _layout(edges)
    out = np.empty(len(vals))
    for s, M in iter_matrix_batches(edges, batch_size, diag=1.0):
        out[s:s + len(M)] = np.linalg.eigvalsh(M)[:, 0]
    return out


# ======================================================================================
# E8: partial correlation
# ======================================================================================
def partial_corr_edges(edges, shrinkage: float = 0.1, batch_size: int = 128) -> pd.DataFrame:
    """E8 (STATELESS). Approximate partial correlations from each child's correlation matrix.

    C_s = (1-a)C + aI (as in E4; invalid non-PD matrices repaired by ensure_pd),
    P = inv(C_s), partial_ij = -P_ij / sqrt(P_ii P_jj).
    This only approximates the true partial correlation: the time series are not available, so
    the precision matrix comes from a shrunk correlation matrix, not from a regularised
    covariance estimate on the original data. Output keeps the input edge names and order.
    """
    vals, rows, cols, names = _layout(edges)
    out = np.empty_like(vals, dtype=np.float64)
    for s, M in iter_matrix_batches(edges, batch_size, diag=1.0):
        P = np.linalg.inv(ensure_pd(shrink(M, shrinkage)))
        d = np.sqrt(np.diagonal(P, axis1=1, axis2=2))
        pc = -P / (d[:, :, None] * d[:, None, :])
        out[s:s + len(M)] = matrix_to_edges(pc, rows, cols)
    index = edges.index if isinstance(edges, pd.DataFrame) else None
    return pd.DataFrame(out, index=index, columns=names)


# ======================================================================================
# E9: per-subject z-scoring
# ======================================================================================
def subject_zscore(edges):
    """E9 / G3 (STATELESS). Z-score each child's edge vector across its own edges (row-wise)."""
    if isinstance(edges, pd.DataFrame):
        v = edges.to_numpy()
        z = (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True)
        return pd.DataFrame(z, index=edges.index, columns=edges.columns)
    v = np.asarray(edges)
    return (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True)


class SubjectZScorer(_Stateless):
    """E9 / G3 (STATELESS). Row-wise z-scoring of each child's edges, as a transformer."""

    def transform(self, X):
        return subject_zscore(X)

    def get_feature_names_out(self, input_features=None):
        return getattr(self, "feature_names_in_", input_features)


# ======================================================================================
# E10: mean-edge regression
# ======================================================================================
def mean_edge_center(edges):
    """E10 (STATELESS). Per child, regress the edges on that child's mean edge and keep residuals.

    Within one child the regressor (the child's mean edge) is a single constant, so the
    least-squares residual is simply edges minus the child's mean edge. This is the cached
    'edges_meanreg' feature set. For the across-children version (each edge regressed on every
    child's mean edge, slope learned on the training fold) use MeanEdgeRegressor.
    """
    if isinstance(edges, pd.DataFrame):
        v = edges.to_numpy()
        return pd.DataFrame(v - v.mean(1, keepdims=True), index=edges.index, columns=edges.columns)
    v = np.asarray(edges)
    return v - v.mean(1, keepdims=True)


class MeanEdgeCenterer(_Stateless):
    """E10 (STATELESS). Transformer wrapper around mean_edge_center()."""

    def transform(self, X):
        return mean_edge_center(X)

    def get_feature_names_out(self, input_features=None):
        return getattr(self, "feature_names_in_", input_features)


class MeanEdgeRegressor(BaseEstimator, TransformerMixin):
    """E10 (FITTED). For every edge, regress its value on each child's mean edge (global
    connectivity) across children; keep residuals.

    fit() learns one intercept and slope per edge from the training rows only; transform()
    removes the predicted part from any child. Removes the global-connectivity confound that
    differs between scanners and sites.
    """

    def fit(self, X, y=None):
        v = np.asarray(X, dtype=float)
        self.n_features_in_ = v.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        g = v.mean(1)
        gc = g - g.mean()
        self.coef_ = (gc @ (v - v.mean(0))) / (gc @ gc)
        self.intercept_ = v.mean(0) - self.coef_ * g.mean()
        return self

    def transform(self, X):
        v = np.asarray(X, dtype=float)
        res = v - (self.intercept_ + np.outer(v.mean(1), self.coef_))
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(res, index=X.index, columns=X.columns)
        return res

    def get_feature_names_out(self, input_features=None):
        return getattr(self, "feature_names_in_", input_features)
