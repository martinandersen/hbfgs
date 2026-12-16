"""Weak Wolfe line search and the L-BFGS two-loop recursion."""

from __future__ import annotations

import math

import numpy as np


def wolfe_linesearch(fun, x, p, f, g, alpha=1.0, c1=1e-4, c2=0.9, maxfev=50):
    """Bisection line search for the weak Wolfe conditions.

    Finds a step ``alpha`` along the descent direction ``p`` that satisfies

    * ``f(x + alpha p) <= f + c1 alpha g.p``     (sufficient decrease)
    * ``grad f(x + alpha p).p >= c2 g.p``         (curvature)

    with ``0 < c1 < c2 < 1``, using a bracketing/bisection scheme
    (Lewis-Overton style): the step is halved after a failed
    decrease test and doubled (or bisected, once bracketed) after a failed
    curvature test. Non-finite function values count as failed decrease.

    At most ``maxfev`` evaluations are used. If the conditions are not met
    within the budget, the largest step that satisfied the sufficient
    decrease condition is returned with ``ok = False``; if no such step was
    found, ``alpha = 0``, ``fnew = f``, ``gnew = g``.

    Returns
    -------
    alpha, fnew, gnew, nfev, ok
    """
    dg = float(g @ p)
    lo, hi = 0.0, math.inf
    nfev = 0
    ok = False
    flo, glo = f, g          # best point satisfying sufficient decrease
    while nfev < maxfev:
        ft, gt = fun(x + alpha * p)
        nfev += 1
        if not math.isfinite(ft) or ft > f + c1 * alpha * dg:
            hi = alpha
            alpha = (lo + hi) / 2
        else:
            lo, flo, glo = alpha, ft, gt
            if float(gt @ p) < c2 * dg:
                alpha = 2 * lo if math.isinf(hi) else (lo + hi) / 2
            else:
                ok = True
                break
    return lo, flo, glo, nfev, ok


def two_loop(q, S, Y, rho, idx, H0):
    """L-BFGS two-loop recursion (Algorithm 2 of the paper).

    Computes ``H q``, where ``H`` is the inverse BFGS matrix obtained by
    applying the updates ``(S[i], Y[i])`` for ``i in idx`` (oldest to newest;
    pairs are stored as rows) to the seed inverse Hessian ``H0``. ``rho[i] = 1 / (y_i . s_i)``.
    ``H0`` is a callable ``q -> H0 q`` (for a Hessian seed ``B0`` this is
    ``q -> B0^{-1} q``).
    """
    q = q.copy()
    a = np.empty(len(idx))
    for t in range(len(idx) - 1, -1, -1):
        i = idx[t]
        a[t] = rho[i] * (S[i] @ q)
        q -= a[t] * Y[i]
    r = H0(q)
    for t, i in enumerate(idx):
        beta = rho[i] * (Y[i] @ r)
        r += (a[t] - beta) * S[i]
    return r
