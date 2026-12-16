"""Tests for the cluster trees and HodlrCholesky."""

import numpy as np
import pytest

from hbfgs import HodlrCholesky, cluster_tree, hodlr_tree


def spd_kernel(n, rng):
    z = np.sort(rng.random(n))
    return np.exp(-np.abs(z[:, None] - z[None, :]) / 0.3) + 0.1 * np.eye(n)


@pytest.fixture
def rng():
    return np.random.default_rng(1)


# ----------------------------------------------------------------------
# Trees
# ----------------------------------------------------------------------

def test_balanced_tree():
    T = hodlr_tree(1000, leaf_size=64)
    assert (T.lo[T.root], T.hi[T.root]) == (0, 1000)
    sz = T.leaf_sizes
    assert sz.max() <= 64 and sz.sum() == 1000
    # Leaves tile 0..n-1 in order.
    assert np.array_equal(T.lo[T.leaves][1:], T.hi[T.leaves][:-1])
    # Post-order: children before parents, subtree = first[k]..k.
    for k in T.internal:
        assert T.left[k] < k and T.right[k] < k
        assert T.first[k] == T.first[T.left[k]]
        assert T.mid[k] == T.hi[T.left[k]] == T.lo[T.right[k]]
        assert T.depth[T.left[k]] == T.depth[k] + 1


def test_block_tree():
    blocks = [3, 5, 2, 7, 1]
    T = hodlr_tree(blocks)
    assert T.leaf_sizes.tolist() == blocks
    assert T.n == sum(blocks)


def test_single_leaf_tree():
    T = hodlr_tree(10, leaf_size=128)
    assert T.nnodes == 1 and T.isleaf[0]
    F = HodlrCholesky(T, 2.0).update(np.ones((10, 1)), np.eye(1))
    assert np.allclose(F.full(), 2 * np.eye(10) + 1)


def test_cluster_tree(rng):
    Z = np.vstack([rng.standard_normal((100, 2)),
                   rng.standard_normal((150, 2)) + 10])
    Z = Z[rng.permutation(250)]
    T = cluster_tree(Z, leaf_size=40)
    assert np.array_equal(np.sort(T.perm), np.arange(250))
    assert np.array_equal(T.perm[T.iperm], np.arange(250))
    # The first split separates the two well-separated clusters.
    i, j = T.left[T.root], T.right[T.root]
    zi = Z[T.perm[T.lo[i]:T.hi[i]], 0]
    zj = Z[T.perm[T.lo[j]:T.hi[j]], 0]
    assert zi.max() < zj.min() or zj.max() < zi.min()
    assert T.leaf_sizes.max() <= 40


def test_cluster_tree_degenerate():
    T = cluster_tree(np.zeros((300, 2)), leaf_size=50)
    assert T.leaf_sizes.max() <= 50 and T.leaf_sizes.sum() == 300


def test_bad_perm():
    with pytest.raises(ValueError):
        hodlr_tree(5, perm=[0, 1, 2, 3, 3])


# ----------------------------------------------------------------------
# HodlrCholesky
# ----------------------------------------------------------------------

def test_scaled_identity(rng):
    F = HodlrCholesky(hodlr_tree(300, leaf_size=32), 2.5)
    x = rng.standard_normal((300, 3))
    assert np.allclose(F @ x, 2.5 * x, atol=1e-12)
    assert np.allclose(F.solve(x), x / 2.5, atol=1e-12)
    assert np.isclose(F.logdet(), 300 * np.log(2.5), rtol=1e-12)
    # Vectors keep their shape.
    v = rng.standard_normal(300)
    assert F.apply(v).shape == (300,)
    assert F.solve(v).shape == (300,)


def test_exact_when_rank_unbounded(rng):
    # With unbounded rank and no robustness modification, the update is exact.
    n = 257
    T = hodlr_tree(n, leaf_size=20)
    W = rng.standard_normal((n, 6))
    G = np.diag([1, 2, 3, 0.5, 0.1, 0.2])
    F = HodlrCholesky(T, 3.0).update(W, G, max_rank=np.inf, delta=1e-12)
    A = 3 * np.eye(n) + W @ G @ W.T
    assert np.allclose(F.full(), A, rtol=1e-10, atol=1e-10)
    # Repeated update keeps exactness.
    W2 = rng.standard_normal((n, 4))
    G2 = 0.3 * np.eye(4)
    F = F.update(W2, G2, max_rank=np.inf, delta=1e-12)
    assert np.allclose(F.full(), A + W2 @ G2 @ W2.T, rtol=1e-10, atol=1e-10)


def test_factor_operations(rng):
    n = 300
    T = hodlr_tree(n, leaf_size=25)
    A = spd_kernel(n, rng)
    F = HodlrCholesky.from_matrix(A, T, max_rank=4)
    L = F.factor()
    B = F.full()
    nB, nL = np.linalg.norm(B, 2), np.linalg.norm(L, 2)
    assert np.allclose(L @ L.T, B, rtol=0, atol=1e-10 * nB)
    X = rng.standard_normal((n, 2))
    assert np.allclose(F.mul_L(X), L @ X, rtol=0, atol=1e-10 * nL)
    assert np.allclose(F.mul_Lt(X), L.T @ X, rtol=0, atol=1e-10 * nL)
    assert np.allclose(F.solve_L(X), np.linalg.solve(L, X), rtol=1e-8)
    assert np.allclose(F.solve_Lt(X), np.linalg.solve(L.T, X), rtol=1e-8)
    assert np.allclose(F.solve(F @ X), X, rtol=1e-8)
    assert np.isclose(F.logdet(), np.sum(np.log(np.linalg.eigvalsh(B))), rtol=1e-8)
    # Leaf (diagonal) blocks are preserved exactly.
    for k in T.leaves:
        r = slice(T.lo[k], T.hi[k])
        assert np.allclose(B[r, r], A[r, r], rtol=0, atol=1e-10 * nB)
    assert F.rank() <= 4
    assert np.linalg.eigvalsh(B).min() > 0


@pytest.mark.parametrize("robustness", ["scale", "clip"])
@pytest.mark.parametrize("r", [0, 3, 7])
def test_update_matches_direct_approximation(rng, robustness, r):
    # Algorithm 3 must produce the same HODLR matrix as compressing the full
    # matrix B + W G W^T directly (Section 4.2).
    n = 400
    T = hodlr_tree(n, leaf_size=30)
    A = spd_kernel(n, rng)
    W = rng.standard_normal((n, 8)) / np.sqrt(n)
    G = rng.standard_normal((8, 8))
    G = G @ G.T
    opt = dict(max_rank=r, delta=0.05, robustness=robustness)
    F = HodlrCholesky.from_matrix(A, T, **opt)
    Fu = F.update(W, G, **opt)
    Fd = HodlrCholesky.from_matrix(F.full() + W @ G @ W.T, T, **opt)
    assert np.allclose(Fu.full(), Fd.full(), rtol=0,
                       atol=1e-9 * np.linalg.norm(A, 2))
    assert np.array_equal(Fu.ranks(), Fd.ranks())


def test_update_from_tiny_leaves(rng):
    # Leaves smaller than r + p (economy QR returns fewer columns).
    n = 64
    T = hodlr_tree(n, leaf_size=4)
    W = rng.standard_normal((n, 6))
    F = HodlrCholesky(T, 1.0).update(W, np.eye(6), max_rank=np.inf, delta=1e-12)
    assert np.allclose(F.full(), np.eye(n) + W @ W.T, atol=1e-10)
    F2 = F.update(W, -0.5 * np.eye(6), max_rank=np.inf, delta=1e-12)
    assert np.allclose(F2.full(), np.eye(n) + 0.5 * W @ W.T, atol=1e-10)


def test_permutation(rng):
    n = 200
    perm = rng.permutation(n)
    T = hodlr_tree(n, leaf_size=16, perm=perm)
    A = spd_kernel(n, rng)
    nA = np.linalg.norm(A, 2)
    F = HodlrCholesky.from_matrix(A, T, max_rank=np.inf, delta=1e-12)
    assert np.allclose(F.full(), A, rtol=0, atol=1e-9 * nA)
    x = rng.standard_normal(n)
    assert np.allclose(F @ x, A @ x, rtol=0, atol=1e-9 * nA)
    assert np.allclose(F.solve(x), np.linalg.solve(A, x), rtol=1e-6)
    W = rng.standard_normal((n, 3))
    Fu = F.update(W, np.eye(3), max_rank=np.inf, delta=1e-12)
    assert np.allclose(Fu.full(), A + W @ W.T, rtol=0, atol=1e-9 * nA)


def test_robustness_bounds_spectrum():
    # The scaled off-diagonal blocks have norm <= 1 - delta, hence B stays
    # SPD even for an aggressive compression of a nearly singular matrix.
    n = 256
    T = hodlr_tree(n, leaf_size=16)
    z = np.linspace(0, 1, n)
    A = np.exp(-(z[:, None] - z[None, :]) ** 2 / 0.5) + 1e-10 * np.eye(n)
    for r in (1, 2, 5):
        F = HodlrCholesky.from_matrix(A, T, max_rank=r, delta=0.1)
        assert np.linalg.eigvalsh(F.full()).min() > 0
        for s in F.sigma:
            if s is not None:
                assert s.max() <= 0.9 + 1e-14


def test_update_is_functional(rng):
    # update returns a new object and leaves the old one unchanged.
    n = 100
    F = HodlrCholesky(hodlr_tree(n, leaf_size=10), 1.0)
    B0 = F.full()
    F2 = F.update(rng.standard_normal((n, 2)), np.eye(2), max_rank=3)
    assert np.array_equal(F.full(), B0)
    assert not np.allclose(F2.full(), B0)


def test_linear_operator(rng):
    n = 120
    A = spd_kernel(n, rng)
    F = HodlrCholesky.from_matrix(A, hodlr_tree(n, leaf_size=16), max_rank=5)
    x = rng.standard_normal(n)
    assert np.allclose(F.as_linear_operator() @ x, F @ x)
    assert np.allclose(F.as_linear_operator(inverse=True) @ x, F.solve(x))


def test_input_validation():
    with pytest.raises(ValueError):
        HodlrCholesky(10, -1.0)
    F = HodlrCholesky(10)
    with pytest.raises(ValueError):
        F.update(np.ones((9, 1)), np.eye(1))
    with pytest.raises(ValueError):
        F.update(np.ones((10, 1)), np.eye(1), delta=1.5)
    with pytest.raises(ValueError):
        F.update(np.ones((10, 1)), np.eye(1), robustness="bogus")


@pytest.mark.parametrize("r", [0, 5])
def test_threaded_update_matches_serial(rng, r):
    n = 4096
    T = hodlr_tree(n, leaf_size=32)
    G = np.eye(6) / n
    F = HodlrCholesky(T, 2.0).update(rng.standard_normal((n, 6)), G, max_rank=r)
    V = rng.standard_normal((n, 6))
    Fs = F.update(V, G, max_rank=r)
    Fp = F.update(V, G, max_rank=r, workers=4)
    x = rng.standard_normal(n)
    assert np.array_equal(Fp.solve(x), Fs.solve(x))
    assert np.array_equal(Fp.ranks(), Fs.ranks())
