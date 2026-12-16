"""H-BFGS and L-BFGS solvers."""

from __future__ import annotations

import math
import time
from typing import Callable, Optional

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import OptimizeResult

from ._linesearch import two_loop, wolfe_linesearch
from .hodlr import CompressionOptions, HodlrCholesky
from .tree import Tree, hodlr_tree

__all__ = ["hbfgs", "lbfgs"]

_EPS = np.finfo(float).eps

_MESSAGES = {
    1: "Gradient tolerance satisfied.",
    2: "Step tolerance satisfied.",
    0: "Maximum number of iterations or function evaluations reached.",
    -1: "Line search failed to find an acceptable step.",
    -2: "Non-finite objective or gradient at the initial point.",
    -3: "Stopped by callback.",
}


def _wrap_fun(fun, jac, args):
    """Return a callable x -> (f, g) with g a 1-D float array."""
    if jac is None or jac is True:
        def fg(x):
            f, g = fun(x, *args)
            return float(f), np.asarray(g, dtype=float).ravel()
    elif callable(jac):
        def fg(x):
            return (float(fun(x, *args)),
                    np.asarray(jac(x, *args), dtype=float).ravel())
    else:
        raise ValueError("jac must be None, True, or a callable")
    return fg


def _check_common(memory, maxiter, c1, c2, disp):
    if int(memory) != memory or memory < 1:
        raise ValueError("memory must be a positive integer")
    if not (maxiter >= 0):
        raise ValueError("maxiter must be nonnegative")
    if not (0 < c1 < c2 < 1):
        raise ValueError("line search parameters must satisfy 0 < c1 < c2 < 1")
    if disp not in (False, None, True, "iter", "final", "off"):
        raise ValueError("disp must be False, True/'final', or 'iter'")


def _disp_mode(disp):
    if disp in (False, None, "off"):
        return "off"
    if disp is True or disp == "final":
        return "final"
    return "iter"


def hbfgs(fun: Callable, x0, *, jac=None, args=(),
          memory: int = 10, reset_interval: float = 200,
          max_rank: float = 10, rank_tol: float = 0.0, delta: float = 1e-2,
          robustness: str = "scale", variant: str = "hessian",
          tree: Optional[Tree] = None, leaf_size: int = 128,
          workers: Optional[int] = None,
          gtol: float = 1e-6, xtol: float = 0.0, maxiter: int = 1000,
          maxfev: float = math.inf, c1: float = 1e-4, c2: float = 0.9,
          max_ls: int = 50, disp=False, disp_interval: int = 1,
          callback: Optional[Callable] = None) -> OptimizeResult:
    r"""Minimize a smooth function with the hierarchical BFGS method (H-BFGS).

    Parameters
    ----------
    fun : callable
        By default ``f, g = fun(x, *args)`` returns the objective value and
        its gradient (as with ``jac=True`` in :func:`scipy.optimize.minimize`).
        If ``jac`` is a callable, ``fun`` returns only ``f`` and
        ``g = jac(x, *args)``. ``x`` is always a 1-D array.
    x0 : array_like
        Starting point. The solution is returned with the shape of ``x0``
        flattened to 1-D.
    jac : None, True or callable, optional
        See ``fun``.
    args : tuple, optional
        Extra arguments passed to ``fun`` (and ``jac``).

    memory : int
        Number of pairs ``m`` collected between seed updates (default 10).
    reset_interval : int or inf
        Seed reset period ``M`` (default 200); ``math.inf`` disables resets.
    max_rank : int or inf
        Maximum off-diagonal rank ``r`` of the seed (default 10). ``0`` gives
        a block-diagonal seed.
    rank_tol : float
        Adaptive rank: keep singular values larger than ``rank_tol`` times
        the largest (default 0).
    delta : float
        Robustness parameter ``delta`` in (0, 1) (default 1e-2).
    robustness : {'scale', 'clip'}
        Scale (paper) or clip the singular values (default ``'scale'``).
    variant : {'hessian', 'inverse'}
        ``'hessian'``: HODLR approximation of the Hessian (H-BFGS);
        ``'inverse'``: of the inverse Hessian (H-BFGS-i).
    tree : Tree, optional
        Cluster tree from :func:`hodlr_tree` or :func:`cluster_tree`
        (default: ``hodlr_tree(n, leaf_size)``).
    leaf_size : int
        Maximum leaf size of the default tree (default 128).
    workers : int, optional
        Number of threads for the seed update (default: serial). See
        :meth:`HodlrCholesky.update`; results are identical to serial.

    gtol : float
        Stop when ``norm(g, inf) <= gtol`` (default 1e-6).
    xtol : float
        Stop when ``norm(s, inf) <= xtol * norm(x, inf)`` (default 0).
    maxiter : int
        Maximum number of iterations (default 1000).
    maxfev : int or inf
        Maximum number of function evaluations (default inf).
    c1, c2 : float
        Weak Wolfe parameters (default 1e-4, 0.9).
    max_ls : int
        Maximum number of function evaluations per line search (default 50).
    disp : bool or {'iter', 'final'}
        Print progress (``'iter'``) or a final summary (``True``/``'final'``).
    disp_interval : int
        With ``disp='iter'``, print every ``disp_interval``-th iteration.
    callback : callable, optional
        ``stop = callback(x, state)`` is called after each iteration;
        ``state`` is an :class:`~scipy.optimize.OptimizeResult` with fields
        ``nit``, ``fun``, ``grad_norm``, ``step_size``, ``nfev``. Return
        ``True`` to stop.

    Returns
    -------
    res : scipy.optimize.OptimizeResult
        With the fields

        ``x``, ``fun``, ``jac``
            Solution, objective value and gradient.
        ``status``, ``success``, ``message``
            ``1`` gradient tolerance satisfied, ``2`` step tolerance
            satisfied, ``0`` maximum number of iterations or function
            evaluations reached, ``-1`` line search failed, ``-2``
            non-finite objective or gradient at ``x0``, ``-3`` stopped by
            the callback. ``success`` is ``status > 0``.
        ``nit``, ``nfev``, ``grad_norm``, ``time``
            Iterations, function evaluations, final ``norm(g, inf)``,
            wall-clock time in seconds.
        ``history``
            Dict of arrays: ``fun`` and ``grad_norm`` at ``x_0, ..., x_k``;
            ``step_size``, ``rank`` (maximum off-diagonal rank of the
            seed) and ``memory_mb`` (storage of seed and stored pairs) for
            iterations ``1, ..., k``.
        ``n_seed_updates``, ``n_resets``, ``n_skipped_pairs``, ``n_skipped_updates``
            Counters. Seed updates are skipped when the compact form is
            numerically singular (pairs nearly linearly dependent).
        ``seed``
            Final seed: an :class:`HodlrCholesky`, or the float ``gamma``
            when the seed is ``gamma * I``.
        ``options``
            Dict with the options used.

    Notes
    -----
    H-BFGS is L-BFGS with a positive definite HODLR seed matrix ``B0`` (see
    :class:`HodlrCholesky`) instead of a scaled identity. Search directions
    are computed with the two-loop recursion using the (at most ``m``) pairs
    collected since the last seed update. Every ``m`` iterations the
    current BFGS matrix ``B0 + W G W^T`` (compact representation of Byrd,
    Nocedal and Schnabel) is compressed into a new HODLR seed with
    off-diagonal rank at most ``r``, and the pairs are discarded. Every
    ``M`` iterations the seed is reset to a scaled identity, which bounds
    the seeds and ensures R-linear convergence under standard assumptions
    (Theorem 5.1 of the paper).

    In detail, iteration ``k = 1, 2, ...`` does the following
    (iteration 0 is a steepest descent step):

    1. If ``k % M == 0``: reset the seed and discard all pairs.
    2. Store the pair ``(s, y)`` from the previous step (skipped if
       ``s.y <= eps ||s|| ||y||``). While the seed is a scaled identity,
       ``H0 = gamma I`` with ``gamma = s.y / y.y`` as in standard L-BFGS.
    3. ``p = -H g`` by the two-loop recursion; ``H0 q = B0^{-1} q``
       (Hessian variant) or ``H0 q = L L^T q`` (inverse variant).
    4. Weak Wolfe line search along ``p``.
    5. If ``m`` pairs are stored: seed update (Algorithm 3), discard the
       pairs. A scaled identity seed is first converted to an HODLR matrix
       ``sigma I`` with ``sigma = s.y / s.s`` (Hessian variant) or
       ``gamma I`` (inverse variant).

    References
    ----------
    F. H. Pedersen and M. S. Andersen, "H-BFGS: a quasi-Newton method with
    hierarchical off-diagonal low rank Hessian approximations",
    Optimization, 2026. doi:10.1080/02331934.2026.2695716

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.sparse import diags
    >>> n = 2000
    >>> A = diags([-1, 2.001, -1], [-1, 0, 1], shape=(n, n)).tocsr()
    >>> b = np.ones(n)
    >>> fun = lambda x: (0.5 * x @ (A @ x) - b @ x, A @ x - b)
    >>> res = hbfgs(fun, np.zeros(n), max_rank=5, memory=10, maxiter=5000)
    >>> res.success
    True
    """
    _check_common(memory, maxiter, c1, c2, disp)
    variant = str(variant).lower()
    if variant not in ("hessian", "inverse"):
        raise ValueError("variant must be 'hessian' or 'inverse'")
    if not (reset_interval >= 1):
        raise ValueError("reset_interval must be >= 1")
    copt = CompressionOptions(max_rank, rank_tol, delta, robustness)
    options = dict(memory=memory, reset_interval=reset_interval,
                   max_rank=max_rank, rank_tol=rank_tol, delta=delta,
                   robustness=copt.robustness, variant=variant, tree=tree,
                   leaf_size=leaf_size, workers=workers, gtol=gtol,
                   xtol=xtol, maxiter=maxiter, maxfev=maxfev, c1=c1, c2=c2, max_ls=max_ls, disp=disp,
                   disp_interval=disp_interval)
    fg = _wrap_fun(fun, jac, args)

    t0 = time.perf_counter()
    x = np.array(x0, dtype=float).ravel()
    n = x.size
    m = int(memory)
    inverse = variant == "inverse"
    if tree is None:
        tree = hodlr_tree(n, leaf_size=leaf_size)
    elif tree.n != n:
        raise ValueError(f"tree dimension ({tree.n}) does not match x0.size ({n})")

    # Pairs collected since the last seed update/reset (stored as rows).
    S = np.zeros((m, n))
    Y = np.zeros((m, n))
    rho = np.zeros(m)
    l = 0

    # Seed: scaled identity H0 = gamma I (seed None) or HODLR.
    seed: Optional[HodlrCholesky] = None
    gamma = 1.0
    seed_mb = 0.0
    seed_rank = 0

    f, g = fg(x)
    nfev = 1
    gnorm = float(np.linalg.norm(g, np.inf))
    h_fun, h_gnorm = [f], [gnorm]
    h_step, h_rank, h_mem = [], [], []

    n_updates = n_resets = n_skipped = n_skipped_updates = 0
    k = 0
    status = 0
    if not (math.isfinite(f) and np.all(np.isfinite(g))):
        status = -2
    elif gnorm <= gtol:
        status = 1

    mode = _disp_mode(disp)
    if mode == "iter":
        print(f"{'Iter':>6}  {'f(x)':>13}  {'||g||_inf':>10}  {'step':>10}  "
              f"{'nfev':>5}  {'rank':>5}")
        print(f"{0:6d}  {f:13.6e}  {gnorm:10.3e}  {'':>10}  {nfev:5d}  {'':>5}")

    s = y = None
    while status == 0 and k < maxiter and nfev < maxfev:
        if k > 0:
            # 1. Periodic reset of the seed.
            if k % reset_interval == 0:
                seed, seed_mb, seed_rank = None, 0.0, 0
                l = 0
                n_resets += 1
            # 2. Store the most recent pair.
            sy = float(s @ y)
            if sy > _EPS * np.linalg.norm(s) * np.linalg.norm(y):
                S[l] = s
                Y[l] = y
                rho[l] = 1.0 / sy
                l += 1
                if seed is None:
                    gamma = sy / float(y @ y)
            else:
                n_skipped += 1

        # 3. Search direction.
        if seed is None:
            H0 = lambda q, gam=gamma: gam * q
        elif inverse:
            H0 = seed.apply
        else:
            H0 = seed.solve
        p = -two_loop(g, S, Y, rho, range(l), H0)
        if not (g @ p < 0):
            # Safeguard (should not happen in exact arithmetic): restart.
            p = -g
            seed, seed_mb, seed_rank, gamma, l = None, 0.0, 0, 1.0, 0
            n_resets += 1

        # 4. Line search.
        alpha, fnew, gnew, nls, _ = wolfe_linesearch(fg, x, p, f, g, 1.0,
                                                     c1, c2, max_ls)
        nfev += nls
        if alpha == 0:
            status = -1
            break
        xnew = x + alpha * p

        # 5. Seed update when m pairs have been collected.
        if l == m:
            new_seed = _update_seed(seed, gamma, S, Y, tree, inverse, copt,
                                    workers)
            if new_seed is not None:
                seed = new_seed
                seed_mb = seed.nbytes / 2**20
                seed_rank = seed.rank()
                n_updates += 1
            else:
                n_skipped_updates += 1
            l = 0

        s = xnew - x
        y = gnew - g
        xnorm = float(np.linalg.norm(x, np.inf))
        x, f, g = xnew, fnew, gnew
        k += 1
        gnorm = float(np.linalg.norm(g, np.inf))

        h_fun.append(f); h_gnorm.append(gnorm); h_step.append(alpha)
        h_rank.append(seed_rank); h_mem.append(seed_mb + 2 * l * n * 8 / 2**20)

        if mode == "iter" and k % disp_interval == 0:
            print(f"{k:6d}  {f:13.6e}  {gnorm:10.3e}  {alpha:10.3e}  "
                  f"{nfev:5d}  {seed_rank:5d}")

        if gnorm <= gtol:
            status = 1
        elif np.linalg.norm(s, np.inf) <= xtol * xnorm:
            status = 2
        # (If the line search ran out of evaluations, the accepted step only
        # satisfies sufficient decrease; a resulting pair with s.y <= 0 is
        # skipped in the next iteration.)
        if status == 0 and callback is not None:
            state = OptimizeResult(nit=k, fun=f, grad_norm=gnorm,
                                   step_size=alpha, nfev=nfev)
            if callback(x, state):
                status = -3

    res = OptimizeResult(
        x=x, fun=f, jac=g, status=status, success=status > 0,
        message=_MESSAGES[status], nit=k, nfev=nfev, grad_norm=gnorm,
        time=time.perf_counter() - t0,
        history=dict(fun=np.array(h_fun), grad_norm=np.array(h_gnorm),
                     step_size=np.array(h_step),
                     rank=np.array(h_rank, dtype=int),
                     memory_mb=np.array(h_mem)),
        n_seed_updates=n_updates, n_resets=n_resets,
        n_skipped_pairs=n_skipped, n_skipped_updates=n_skipped_updates,
        seed=gamma if seed is None else seed, options=options)
    if mode != "off":
        print(f"H-BFGS: {res.message}\n  {k} iterations, {nfev} function "
              f"evaluations, f = {f:.6e}, ||g||_inf = {gnorm:.3e}, "
              f"{res.time:.2f} s")
    return res


def _update_seed(seed, gamma, S, Y, tree, inverse, copt, workers=None):
    """Compress B0 + W G W^T (or H0 + W G W^T) into a new HODLR seed.

    Returns None (and the seed is left unchanged) if the small matrix that
    defines the compact representation is numerically singular, which
    happens when the pairs are nearly linearly dependent (typically close to
    convergence, at the level of rounding errors).
    """
    m = S.shape[0]
    SY = S @ Y.T                                   # SY[i, j] = s_i . y_j
    try:
        if inverse:
            # Compact inverse BFGS: H = H0 + [S, H0 Y] M [S^T; Y^T H0] with
            # M = [Ri^T (D + Y^T H0 Y) Ri, -Ri^T; -Ri, 0], Ri = inv(triu(SY)).
            if seed is None:
                seed = HodlrCholesky(tree, gamma)
                HY = gamma * Y.T
            else:
                HY = seed.apply(Y.T)
            Rs = np.triu(SY)
            Ri = solve_triangular(Rs, np.eye(m), check_finite=False)
            rcond = 1.0 / (np.linalg.norm(Rs, 1) * np.linalg.norm(Ri, 1))
            G = np.block([[Ri.T @ (np.diag(np.diag(SY)) + Y @ HY) @ Ri, -Ri.T],
                          [-Ri, np.zeros((m, m))]])
            W = np.concatenate((S.T, HY), axis=1)
        else:
            # Compact BFGS: B = B0 - [B0 S, Y] inv(K) [S^T B0; Y^T] with
            # K = [S^T B0 S, L; L^T, -D], L = tril(SY, -1), D = diag(SY).
            if seed is None:
                s, y = S[-1], Y[-1]
                sigma = float(s @ y) / float(s @ s)
                seed = HodlrCholesky(tree, sigma)
                BS = sigma * S.T
            else:
                BS = seed.apply(S.T)
            Lt = np.tril(SY, -1)
            K = np.block([[S @ BS, Lt], [Lt.T, -np.diag(np.diag(SY))]])
            G = -np.linalg.inv(K)
            rcond = 1.0 / (np.linalg.norm(K, 1) * np.linalg.norm(G, 1))
            W = np.concatenate((BS, Y.T), axis=1)
    except np.linalg.LinAlgError:
        return None
    if not (rcond > _EPS and np.all(np.isfinite(G))):
        return None
    return seed.update(W, G, options=copt, workers=workers)


def lbfgs(fun: Callable, x0, *, jac=None, args=(), memory: int = 10,
          gtol: float = 1e-6, xtol: float = 0.0, maxiter: int = 1000,
          maxfev: float = math.inf, c1: float = 1e-4, c2: float = 0.9,
          max_ls: int = 50, disp=False, disp_interval: int = 1,
          callback: Optional[Callable] = None) -> OptimizeResult:
    """Limited-memory BFGS method (reference implementation).

    Standard L-BFGS (Algorithm 1 of the H-BFGS paper) with the ``memory``
    most recent pairs and the seed ``H0 = gamma I``,
    ``gamma = s.y / y.y``. It uses the same interface, line search,
    stopping criteria and output format as :func:`hbfgs`, so the two methods
    can be compared directly. See :func:`hbfgs` for the parameters; the
    result has no seed-related counters, and ``seed`` is ``gamma``.
    """
    _check_common(memory, maxiter, c1, c2, disp)
    options = dict(memory=memory, gtol=gtol, xtol=xtol, maxiter=maxiter,
                   maxfev=maxfev, c1=c1, c2=c2, max_ls=max_ls, disp=disp,
                   disp_interval=disp_interval)
    fg = _wrap_fun(fun, jac, args)

    t0 = time.perf_counter()
    x = np.array(x0, dtype=float).ravel()
    n = x.size
    m = int(memory)
    S = np.zeros((m, n))
    Y = np.zeros((m, n))
    rho = np.zeros(m)
    order = []                  # buffer slots, oldest to newest
    gamma = 1.0

    f, g = fg(x)
    nfev = 1
    gnorm = float(np.linalg.norm(g, np.inf))
    h_fun, h_gnorm, h_step, h_mem = [f], [gnorm], [], []

    n_skipped = 0
    k = 0
    status = 0
    if not (math.isfinite(f) and np.all(np.isfinite(g))):
        status = -2
    elif gnorm <= gtol:
        status = 1

    mode = _disp_mode(disp)
    if mode == "iter":
        print(f"{'Iter':>6}  {'f(x)':>13}  {'||g||_inf':>10}  {'step':>10}  {'nfev':>5}")
        print(f"{0:6d}  {f:13.6e}  {gnorm:10.3e}  {'':>10}  {nfev:5d}")

    s = y = None
    while status == 0 and k < maxiter and nfev < maxfev:
        if k > 0:
            sy = float(s @ y)
            if sy > _EPS * np.linalg.norm(s) * np.linalg.norm(y):
                if len(order) < m:
                    slot = len(order)
                    order.append(slot)
                else:
                    slot = order.pop(0)
                    order.append(slot)
                S[slot] = s
                Y[slot] = y
                rho[slot] = 1.0 / sy
                gamma = sy / float(y @ y)
            else:
                n_skipped += 1

        p = -two_loop(g, S, Y, rho, order, lambda q, gam=gamma: gam * q)
        if not (g @ p < 0):
            p = -g
            order, gamma = [], 1.0

        alpha, fnew, gnew, nls, _ = wolfe_linesearch(fg, x, p, f, g, 1.0,
                                                     c1, c2, max_ls)
        nfev += nls
        if alpha == 0:
            status = -1
            break
        xnew = x + alpha * p

        s = xnew - x
        y = gnew - g
        xnorm = float(np.linalg.norm(x, np.inf))
        x, f, g = xnew, fnew, gnew
        k += 1
        gnorm = float(np.linalg.norm(g, np.inf))

        h_fun.append(f); h_gnorm.append(gnorm); h_step.append(alpha)
        h_mem.append(2 * len(order) * n * 8 / 2**20)
        if mode == "iter" and k % disp_interval == 0:
            print(f"{k:6d}  {f:13.6e}  {gnorm:10.3e}  {alpha:10.3e}  {nfev:5d}")

        if gnorm <= gtol:
            status = 1
        elif np.linalg.norm(s, np.inf) <= xtol * xnorm:
            status = 2
        if status == 0 and callback is not None:
            state = OptimizeResult(nit=k, fun=f, grad_norm=gnorm,
                                   step_size=alpha, nfev=nfev)
            if callback(x, state):
                status = -3

    res = OptimizeResult(
        x=x, fun=f, jac=g, status=status, success=status > 0,
        message=_MESSAGES[status], nit=k, nfev=nfev, grad_norm=gnorm,
        time=time.perf_counter() - t0,
        history=dict(fun=np.array(h_fun), grad_norm=np.array(h_gnorm),
                     step_size=np.array(h_step), memory_mb=np.array(h_mem)),
        n_skipped_pairs=n_skipped, seed=gamma, options=options)
    if mode != "off":
        print(f"L-BFGS: {res.message}\n  {k} iterations, {nfev} function "
              f"evaluations, f = {f:.6e}, ||g||_inf = {gnorm:.3e}, "
              f"{res.time:.2f} s")
    return res
