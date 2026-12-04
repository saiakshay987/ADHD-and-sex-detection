"""Edge <-> matrix round trip, symmetry, diagonal, parsed order, and stateless connectome features."""
import numpy as np
import pandas as pd
import pytest

from src.config import DATA_DIR, RAW_FILES
from src.connectome import (edge_names, edges_to_matrix, eigen_spectrum, fisher_z, global_efficiency_wei,
                            matrix_to_edges, mean_edge_center, min_eigenvalues, node_stats,
                            parse_edge_names, partial_corr_edges, subject_zscore,
                            threshold_proportional)

R = 12


def _random_corr(n, R=R, T=40, seed=0):
    rng = np.random.default_rng(seed)
    C = np.array([np.corrcoef(rng.normal(size=(R, T))) for _ in range(n)])
    C = (C + np.transpose(C, (0, 2, 1))) / 2          # corrcoef is symmetric only up to 1 ulp
    C[:, np.arange(R), np.arange(R)] = 1.0
    return C


def _edges_df(C, shuffle=False, seed=0):
    r, c = np.triu_indices(C.shape[-1], 1)
    df = pd.DataFrame(matrix_to_edges(C, r, c), columns=edge_names(r, c))
    if shuffle:  # column order must not matter: names are parsed
        df = df.sample(frac=1.0, axis=1, random_state=seed)
    return df


def test_parse_edge_names():
    rows, cols = parse_edge_names(["0throw_1thcolumn", "3throw_199thcolumn", "198throw_199thcolumn"])
    assert rows.tolist() == [0, 3, 198] and cols.tolist() == [1, 199, 199]
    with pytest.raises(ValueError):
        parse_edge_names(["5throw_2thcolumn"])            # lower triangle
    with pytest.raises(ValueError):
        parse_edge_names(["0throw_1thcolumn", "0throw_1thcolumn"])
    with pytest.raises(ValueError):
        parse_edge_names(["edge_7"])


@pytest.mark.parametrize("shuffle", [False, True])
def test_round_trip_exact(shuffle):
    C = _random_corr(5)
    df = _edges_df(C, shuffle=shuffle)
    M = edges_to_matrix(df)
    assert np.array_equal(M, C)                                      # exact, diagonal = 1
    rows, cols = parse_edge_names(df.columns)
    back = matrix_to_edges(M, rows, cols)
    assert np.array_equal(back, df.to_numpy())                      # exact round trip


def test_matrix_symmetric_with_unit_diagonal():
    M = edges_to_matrix(_edges_df(_random_corr(3), shuffle=True))
    assert np.array_equal(M, np.transpose(M, (0, 2, 1)))
    assert np.all(np.diagonal(M, axis1=1, axis2=2) == 1.0)


def test_specific_named_columns_land_in_the_right_cell():
    C = _random_corr(2)
    df = _edges_df(C, shuffle=True)
    M = edges_to_matrix(df)
    for name, (i, j) in {"0throw_1thcolumn": (0, 1), "3throw_7thcolumn": (3, 7),
                         "10throw_11thcolumn": (10, 11)}.items():
        assert np.array_equal(M[:, i, j], df[name].to_numpy())
        assert np.array_equal(M[:, j, i], df[name].to_numpy())


@pytest.mark.parametrize("split", ["train", "test"])
def test_real_file_header_order(split):
    """The WiDS header parses to a full 200x200 upper triangle; spot-check named columns."""
    path = DATA_DIR / RAW_FILES[(split, "new")]["connectome"]
    if not path.exists():
        pytest.skip("raw data not present")
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    assert header[0] == "participant_id"
    names = header[1:]
    rows, cols = parse_edge_names(names)
    assert len(names) == 200 * 199 // 2
    pos = {n: k for k, n in enumerate(names)}
    assert (rows[pos["0throw_1thcolumn"]], cols[pos["0throw_1thcolumn"]]) == (0, 1)
    assert (rows[pos["57throw_123thcolumn"]], cols[pos["57throw_123thcolumn"]]) == (57, 123)
    assert (rows[pos["198throw_199thcolumn"]], cols[pos["198throw_199thcolumn"]]) == (198, 199)
    # Documented fact used by the ndarray fallback: the file order is row-major upper triangle.
    r, c = np.triu_indices(200, 1)
    assert np.array_equal(rows, r) and np.array_equal(cols, c)


def test_fisher_z_and_rowwise_steps():
    df = _edges_df(_random_corr(4))
    z = fisher_z(df)
    assert np.allclose(np.tanh(z.to_numpy()), df.to_numpy())
    assert np.isfinite(fisher_z(np.array([[1.0, -1.0]]))).all()
    sz = subject_zscore(df).to_numpy()
    assert np.allclose(sz.mean(1), 0) and np.allclose(sz.std(1), 1)
    mc = mean_edge_center(df).to_numpy()
    assert np.allclose(mc.mean(1), 0)
    assert np.allclose(mc - df.to_numpy(), -df.to_numpy().mean(1, keepdims=True))


def test_node_stats_match_manual():
    C = _random_corr(2)
    ns = node_stats(_edges_df(C, shuffle=True))
    off = C[0] - np.diag(np.diag(C[0]))
    assert np.isclose(ns.loc[0, "strength_r003"], off[3].sum())
    assert np.isclose(ns.loc[0, "pos_strength_r003"], off[3][off[3] > 0].sum())
    assert np.isclose(ns.loc[0, "neg_strength_r003"], off[3][off[3] < 0].sum())
    assert np.isclose(ns.loc[0, "sd_r003"], np.delete(C[0][3], 3).std())


def test_eigen_and_partial_corr():
    C = _random_corr(3)
    df = _edges_df(C)
    ev = eigen_spectrum(df, k=5).to_numpy()
    assert np.allclose(ev[0], np.sort(np.linalg.eigvalsh(C[0]))[::-1][:5])
    assert np.allclose(min_eigenvalues(df), np.linalg.eigvalsh(C)[:, 0])
    pc = partial_corr_edges(df, shrinkage=0.0)
    P = np.linalg.inv(C[0])
    assert np.isclose(pc.iloc[0]["0throw_1thcolumn"], -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]))


def test_threshold_and_efficiency_against_bct():
    bct = pytest.importorskip("bct")
    C = _random_corr(1, R=30, T=60)[0]
    W = threshold_proportional(C, 0.2)
    assert np.allclose(W, W.T) and (np.diag(W) == 0).all()
    n_kept = (np.triu(W, 1) > 0).sum()
    assert n_kept <= round(0.2 * 30 * 29 / 2)
    assert np.isclose(global_efficiency_wei(W), bct.efficiency_wei(W))


def test_ensure_pd_repairs_only_invalid_matrices():
    from src.connectome import ensure_pd
    C = _random_corr(2, R=20, T=80)
    bad = C[1].copy()
    bad[:10, 10:] = bad[10:, :10] = 0.0          # block of zero edges ...
    bad[0, 1:] = bad[1:, 0] = 0.95               # ... plus an inconsistent row -> not PD
    assert np.linalg.eigvalsh(bad)[0] < 0
    out = ensure_pd(np.stack([C[0], bad]))
    assert np.array_equal(out[0], C[0])                     # valid matrix untouched
    assert np.linalg.eigvalsh(out[1])[0] > 0                # repaired matrix is PD
    assert np.allclose(np.diag(out[1]), 1.0) and np.allclose(out[1], out[1].T)
