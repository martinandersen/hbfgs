"""Tests for hbfgs and lbfgs."""

import numpy as np
import pytest

from hbfgs import hbfgs, hodlr_tree, lbfgs


def quadratic(n, seed=3):
    """Kernel ridge regression with sorted 1-D points (strong HODLR structure)."""
    rng = np.random.default_rng(seed)
    z = np.sort(rng.random(n))
    A = np.exp(-(z[:, None] - z[None, :]) ** 2 / (2 * 0.05 ** 2)) + 1e-2 * np.eye(n)
    xs = rng.standard_normal(n)
    b = A @ xs

    def fun(x):
        Ax = A @ x
        return 0.5 * x @ Ax - b @ x, Ax - b

    return fun, xs, n


def rosen(x):
    f = np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)
    g = np.zeros_like(x)
    g[:-1] = -400 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2 * (1 - x[:-1])
    g[1:] += 200 * (x[1:] - x[:-1] ** 2)
    return f, g


@pytest.mark.parametrize("variant", ["hessian", "inverse"])
@pytest.mark.parametrize("r", [0, 5])
def test_quadratic_all_variants(variant, r):
    fun, xs, n = quadratic(600)
    res = hbfgs(fun, np.zeros(n), variant=variant, max_rank=r, memory=5,
                leaf_size=64, maxiter=2000, gtol=1e-6)
    assert res.status == 1, res.message
    assert np.abs(res.x - xs).max() < 1e-4
    assert res.n_seed_updates > 0


def test_hbfgs_beats_lbfgs_on_structured_problem():
    fun, _, n = quadratic(800)
    rh = hbfgs(fun, np.zeros(n), max_rank=10, memory=10, leaf_size=64,
               gtol=1e-6, maxiter=5000)
    rl = lbfgs(fun, np.zeros(n), memory=10, gtol=1e-6, maxiter=5000)
    assert rh.success and rl.success
    assert rh.nit < rl.nit


def test_rosenbrock():
    x0 = -np.ones(20)
    res = lbfgs(rosen, x0, memory=5, maxiter=5000)
    assert res.status == 1
    assert np.allclose(res.x, 1, atol=1e-4)
    res = hbfgs(rosen, x0, memory=5, leaf_size=4, max_rank=2, maxiter=5000)
    assert res.status == 1
    assert np.allclose(res.x, 1, atol=1e-4)


def test_options_and_output():
    fun, _, n = quadratic(200)
    res = hbfgs(fun, np.zeros(n), maxiter=7, gtol=0)
    assert res.status == 0 and res.nit == 7 and not res.success
    h = res.history
    assert h["fun"].size == 8 and h["grad_norm"].size == 8
    assert h["step_size"].size == 7 and h["rank"].size == 7
    assert np.all(np.diff(h["fun"]) <= 0)
    assert res.fun == h["fun"][-1]
    # Callback can stop the solver.
    res = hbfgs(fun, np.zeros(n), callback=lambda x, s: s.nit >= 3)
    assert res.status == -3 and res.nit == 3
    # Tree dimension must match.
    with pytest.raises(ValueError, match="tree dimension"):
        hbfgs(fun, np.zeros(n), tree=hodlr_tree(n + 1))
    with pytest.raises(ValueError):
        hbfgs(fun, np.zeros(n), c1=0.95)


def test_separate_jac_and_args():
    fun, xs, n = quadratic(100)
    f = lambda x, c: c * fun(x)[0]
    g = lambda x, c: c * fun(x)[1]
    res = lbfgs(f, np.zeros(n), jac=g, args=(2.0,), maxiter=3000)
    assert res.success
    assert np.abs(res.x - xs).max() < 1e-3


def test_nonfinite_start():
    res = hbfgs(lambda x: (np.nan, x), np.ones(3))
    assert res.status == -2 and res.nit == 0


def test_reset_interval():
    fun, _, n = quadratic(300)
    res = hbfgs(fun, np.zeros(n), memory=5, reset_interval=20, maxiter=100,
                gtol=0, leaf_size=32)
    assert res.n_resets == 4          # at k = 20, 40, 60, 80
    assert res.n_seed_updates > 0


def test_workers_give_identical_iterates():
    fun, _, n = quadratic(600)
    a = hbfgs(fun, np.zeros(n), memory=5, leaf_size=16, max_rank=4, maxiter=60, gtol=0)
    b = hbfgs(fun, np.zeros(n), memory=5, leaf_size=16, max_rank=4, maxiter=60, gtol=0,
              workers=3)
    assert np.array_equal(a.x, b.x)
