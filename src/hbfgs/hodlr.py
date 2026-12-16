"""Positive definite HODLR matrices in generalized Cholesky form.

See :class:`HodlrCholesky`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy.linalg import qr, svd
from scipy.linalg.lapack import dtrtrs

from .tree import Tree, hodlr_tree

__all__ = ["HodlrCholesky", "CompressionOptions"]

_EPS = np.finfo(float).eps


@dataclass(frozen=True)
class CompressionOptions:
    """Options of the HODLR compression (see :meth:`HodlrCholesky.update`).

    Attributes
    ----------
    max_rank : float
        Maximum off-diagonal rank ``r`` (``0``: block diagonal;
        ``np.inf``: no cap). Default 10.
    rank_tol : float
        Adaptive rank: keep singular values larger than ``rank_tol`` times
        the largest one. Default 0.
    delta : float
        Robustness parameter in (0, 1): the scaled off-diagonal blocks have
        norm at most ``1 - delta``. Default 1e-2.
    robustness : {'scale', 'clip'}
        ``'scale'`` (paper) multiplies all singular values by
        ``(1 - delta) / sigma_1`` if ``sigma_1 > 1 - delta``; ``'clip'``
        replaces ``sigma_i`` by ``min(sigma_i, 1 - delta)``.
    """

    max_rank: float = 10
    rank_tol: float = 0.0
    delta: float = 1e-2
    robustness: str = "scale"

    def __post_init__(self):
        if not (self.max_rank >= 0):
            raise ValueError("max_rank must be nonnegative")
        if not (self.rank_tol >= 0):
            raise ValueError("rank_tol must be nonnegative")
        if not (0 < self.delta < 1):
            raise ValueError("delta must be in (0, 1)")
        rob = str(self.robustness).lower()
        if rob not in ("scale", "clip"):
            raise ValueError("robustness must be 'scale' or 'clip'")
        object.__setattr__(self, "robustness", rob)


class HodlrCholesky:
    r"""Symmetric positive definite HODLR matrix stored as ``B = L L^T``.

    An ``HodlrCholesky`` object represents a symmetric positive definite
    matrix ``B`` (``n x n``) with hierarchically off-diagonal low-rank
    (HODLR) structure through a generalized Cholesky factor ``L`` with
    ``B = L L^T``. It is the seed matrix used by :func:`hbfgs.hbfgs`.

    Parameters
    ----------
    tree : Tree or int
        Cluster tree (see :func:`hodlr_tree`, :func:`cluster_tree`), or the
        dimension ``n`` (then ``hodlr_tree(n)`` is used).
    sigma : float, optional
        The matrix is initialized to ``sigma * I`` (default 1).

    Notes
    -----
    **Structure.** For a leaf node ``k`` the diagonal block is
    ``B_kk = R_k R_k^T``, where ``R_k`` is a dense lower triangular Cholesky
    factor. For an internal node ``k`` with children ``i < j`` the factor is
    defined recursively as

    .. math::

        L_k = \operatorname{blkdiag}(L_i, L_j)\, E_k, \qquad
        E_k = \begin{bmatrix} I & 0 \\ Q S U^T & \Lambda \end{bmatrix},

    where ``U`` (``n_i x r``) and ``Q`` (``n_j x r``) have orthonormal
    columns, ``S = diag(sigma)`` holds the singular values of the scaled
    off-diagonal block with ``max(sigma) <= 1 - delta < 1``, and
    ``Lambda = I - Q diag(1 - sqrt(1 - sigma**2)) Q^T`` is the symmetric
    square root of the Schur complement ``I - Q S^2 Q^T``. Consequently

    .. math::

        B_{kk} = \operatorname{blkdiag}(L_i, L_j)
        \begin{bmatrix} I & U S Q^T \\ Q S U^T & I \end{bmatrix}
        \operatorname{blkdiag}(L_i, L_j)^T,

    which is exactly the HODLR approximation of Section 4.2 of the paper.

    Unrolling the recursion gives ``L = D E_deep ... E_root`` with
    ``D = blkdiag(R_leaves)``. Because nodes are numbered in post-order,
    products with ``L``, ``L^T``, ``L^{-1}``, ``L^{-T}`` are single loops over
    the nodes. With ``O(1)`` leaf size, ``O(log n)`` levels and rank ``r``
    they cost ``O(r n log n)`` per vector, as does the storage.

    **Orderings.** :meth:`apply`, :meth:`solve`, :meth:`update`,
    :meth:`full`, and ``@`` work in the original variable ordering. The
    factor-level methods :meth:`mul_L`, :meth:`mul_Lt`, :meth:`solve_L`,
    :meth:`solve_Lt` and :meth:`factor` work in the tree ordering, i.e. on
    ``x[tree.perm]``.

    Objects are immutable: :meth:`update` returns a new object (which shares
    unchanged blocks with the old one).

    Examples
    --------
    >>> F = HodlrCholesky(hodlr_tree(1000, leaf_size=64), 2.0)
    >>> W = np.random.default_rng(0).standard_normal((1000, 4))
    >>> F = F.update(W, np.eye(4), max_rank=5)     # B ~ 2 I + W W^T
    >>> x = F.solve(np.ones(1000))                 # B \\ 1

    References
    ----------
    F. H. Pedersen and M. S. Andersen, "H-BFGS: a quasi-Newton method with
    hierarchical off-diagonal low rank Hessian approximations",
    Optimization, 2026. doi:10.1080/02331934.2026.2695716
    """

    __slots__ = ("tree", "_R", "_U", "_Q", "_S", "_A", "_B", "_C")

    def __init__(self, tree, sigma: float = 1.0):
        if np.ndim(tree) == 0 and not isinstance(tree, Tree):
            tree = hodlr_tree(int(tree))
        if not isinstance(tree, Tree):
            raise TypeError("tree must be a Tree or an integer dimension")
        sigma = float(sigma)
        if not (np.isfinite(sigma) and sigma > 0):
            raise ValueError("sigma must be a positive finite scalar")
        N = tree.nnodes
        self.tree = tree
        self._R: List[Optional[np.ndarray]] = [None] * N
        self._U: List[Optional[np.ndarray]] = [None] * N
        self._Q: List[Optional[np.ndarray]] = [None] * N
        self._S: List[Optional[np.ndarray]] = [None] * N  # None: rank 0
        self._A: List[Optional[np.ndarray]] = [None] * N  # 1 - sqrt(1-s^2)
        self._B: List[Optional[np.ndarray]] = [None] * N  # 1/sqrt(1-s^2) - 1
        self._C: List[Optional[np.ndarray]] = [None] * N  # s/sqrt(1-s^2)
        rs = np.sqrt(sigma)
        for k in tree.leaves.tolist():
            self._R[k] = rs * np.eye(tree.hi[k] - tree.lo[k], order="F")

    def _copy(self) -> "HodlrCholesky":
        F = object.__new__(HodlrCholesky)
        F.tree = self.tree
        for name in ("_R", "_U", "_Q", "_S", "_A", "_B", "_C"):
            setattr(F, name, list(getattr(self, name)))
        return F

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------
    @property
    def n(self) -> int:
        """Matrix dimension."""
        return self.tree.n

    @property
    def shape(self):
        return (self.tree.n, self.tree.n)

    @property
    def R(self):
        """``R[k]``: lower triangular Cholesky factor of leaf ``k`` (else None)."""
        return tuple(self._R)

    @property
    def U(self):
        """``U[k]``: ``n_i x r`` orthonormal basis (left child rows), or None."""
        return tuple(self._U)

    @property
    def Q(self):
        """``Q[k]``: ``n_j x r`` orthonormal basis (right child rows), or None."""
        return tuple(self._Q)

    @property
    def sigma(self):
        """``sigma[k]``: singular values (all < 1) of node ``k``, or None."""
        return tuple(self._S)

    def ranks(self) -> np.ndarray:
        """Off-diagonal rank of every node (0 for leaves)."""
        return np.array([0 if s is None else s.size for s in self._S], dtype=int)

    def rank(self) -> int:
        """Maximum off-diagonal rank (0 for a block diagonal matrix)."""
        r = self.ranks()
        return int(r.max()) if r.size else 0

    @property
    def nbytes(self) -> int:
        """Storage of the factor in bytes (leaf factors stored as dense blocks)."""
        b = 0
        for lst in (self._R, self._U, self._Q):
            b += sum(a.nbytes for a in lst if a is not None)
        b += 4 * sum(s.nbytes for s in self._S if s is not None)
        return b

    def logdet(self) -> float:
        """``log(det(B))``, computed from the factor in ``O(n)`` time."""
        d = 0.0
        for k in self.tree.leaves.tolist():
            d += 2.0 * np.sum(np.log(np.diag(self._R[k])))
        for s in self._S:
            if s is not None:
                d += np.sum(np.log1p(-s * s))
        return float(d)

    def full(self) -> np.ndarray:
        """Dense matrix ``B`` (original ordering). ``O(n^2)`` memory."""
        M = self.apply(np.eye(self.n))
        return (M + M.T) / 2

    def factor(self) -> np.ndarray:
        """Dense generalized Cholesky factor ``L`` (tree ordering)."""
        return self.mul_L(np.eye(self.n))

    def __repr__(self):
        T = self.tree
        return (f"HodlrCholesky(n={T.n}, leaves={T.leaves.size} "
                f"(max size {T.leaf_sizes.max()}), levels={T.height}, "
                f"max rank={self.rank()}, {self.nbytes / 2**20:.2f} MB)")

    # ------------------------------------------------------------------
    # Matrix operations (original ordering)
    # ------------------------------------------------------------------
    def apply(self, x) -> np.ndarray:
        """Return ``B @ x`` for a vector or matrix ``x``."""
        return self._sandwich(x, self.mul_Lt, self.mul_L)

    def solve(self, x) -> np.ndarray:
        """Return ``B^{-1} x`` for a vector or matrix ``x``."""
        return self._sandwich(x, self.solve_L, self.solve_Lt)

    def __matmul__(self, x):
        return self.apply(x)

    def _sandwich(self, x, first, second):
        x = np.asarray(x, dtype=float)
        if x.shape[0] != self.n:
            raise ValueError(f"expected {self.n} rows, got {x.shape[0]}")
        p = self.tree.perm
        if p is None:
            return second(first(x))
        y = np.empty_like(x)
        y[p] = second(first(x[p]))
        return y

    def as_linear_operator(self, inverse: bool = False):
        """``scipy.sparse.linalg.LinearOperator`` for ``B`` (or ``B^{-1}``)."""
        from scipy.sparse.linalg import LinearOperator
        f = self.solve if inverse else self.apply
        return LinearOperator(self.shape, matvec=f, matmat=f, rmatvec=f,
                              rmatmat=f, dtype=float)

    # ------------------------------------------------------------------
    # Factor operations (tree ordering)
    # ------------------------------------------------------------------
    def mul_L(self, X) -> np.ndarray:
        """Return ``L @ X`` (tree ordering)."""
        return _kernel(_mul_L, self, X)

    def mul_Lt(self, X) -> np.ndarray:
        """Return ``L.T @ X`` (tree ordering)."""
        return _kernel(_mul_Lt, self, X)

    def solve_L(self, X) -> np.ndarray:
        """Return ``L^{-1} X`` (tree ordering)."""
        return _kernel(_solve_L, self, X)

    def solve_Lt(self, X) -> np.ndarray:
        """Return ``L^{-T} X`` (tree ordering)."""
        return _kernel(_solve_Lt, self, X)

    # ------------------------------------------------------------------
    # Low-rank update with compression (Algorithm 3)
    # ------------------------------------------------------------------
    def update(self, W, G, *, max_rank: float = 10, rank_tol: float = 0.0,
               delta: float = 1e-2, robustness: str = "scale",
               options: Optional[CompressionOptions] = None,
               workers: Optional[int] = None) -> "HodlrCholesky":
        r"""HODLR-compressed symmetric low-rank update.

        Returns a new object with the HODLR approximation
        ``Lt Lt^T`` of ``B + W G W^T``, where ``W`` is ``n x p`` and ``G`` is
        a symmetric ``p x p`` matrix. ``B + W G W^T`` must be positive
        definite. This is Algorithm 3 ("Hierarchical low-rank update with
        compression") of the paper:

        * leaf blocks are updated exactly (dense Cholesky),
        * at every internal node ``k`` with children ``i, j``, the new
          scaled off-diagonal block
          ``Lt_i^{-1} (L_i U S Q^T L_j^T + W_i G W_j^T) Lt_j^{-T}``
          is compressed by two thin QR factorizations and an SVD of size
          ``(r+p) x (r+p)``, followed by singular value scaling/clipping
          (robustness) and rank truncation.

        Parameters
        ----------
        W : array_like, shape (n, p)
        G : array_like, shape (p, p)
            Symmetric (it is symmetrized).
        max_rank, rank_tol, delta, robustness
            Compression options, see :class:`CompressionOptions`.
        options : CompressionOptions, optional
            Overrides the individual keyword arguments.
        workers : int, optional
            Number of threads (default: serial). Independent subtrees are
            updated concurrently; NumPy/SciPy release the GIL inside BLAS
            and LAPACK, so threads run in parallel. The result is identical
            to the serial update. Pays off for large ``n`` (tens of
            thousands of variables) with BLAS itself single-threaded (e.g.
            ``OMP_NUM_THREADS=1`` or ``threadpoolctl``); see the README.

        Returns
        -------
        HodlrCholesky

        Notes
        -----
        *Implementation (fused sweeps).* For an internal node ``k`` with
        children ``i, j`` Algorithm 3 needs ``Z1 = Lt_i^{-1} L_i U_k`` and
        ``Y1 = Lt_j^{-1} L_j Q_k S_k``, plus ``Lt_c^{-1} W_c`` for the update.
        Restricted to a subtree, ``Lt^{-1} L`` is
        ``Et_root^{-1} ... Et_deep^{-1} (Dt^{-1} D) E_deep ... E_root``, so all
        of these are obtained from a single block ``X = [W, X_0, X_1, ...]``
        whose column group ``X_d`` holds the old bases of all nodes at depth
        ``d`` (nodes at one depth have disjoint rows, so they share
        columns):

        1. top-down sweep (parents first): apply the old ``E_e`` to the
           columns of the strict ancestors of ``e``;
        2. bottom-up sweep (children first): at a leaf, update the Cholesky
           factor and apply ``Rt^{-1} R`` (and ``Rt^{-1}`` to ``W``); at an
           internal node read ``Z1``, ``Y1`` and ``Lt^{-1} W`` from ``X``,
           compress, and apply the new ``Et_k^{-1}`` to the columns of the
           ancestors and to the ``W`` columns.

        Every block of the factor is touched once per sweep, and all
        operations are BLAS-3 on ``p + r * depth`` columns.
        """
        opt = options if options is not None else CompressionOptions(
            max_rank, rank_tol, delta, robustness)
        T = self.tree
        W = np.asarray(W, dtype=float)
        G = np.asarray(G, dtype=float)
        if W.ndim == 1:
            W = W[:, None]
        if G.ndim == 0:
            G = G.reshape(1, 1)
        n, p = W.shape
        if n != T.n or G.shape != (p, p):
            raise ValueError(f"expected W (n x p) and G (p x p) with n = {T.n}")
        if T.perm is not None:
            W = W[T.perm]
        G = (G + G.T) / 2
        F = self._copy()
        lo, hi, mid, isleaf, depth, _ = T._lists

        if opt.max_rank == 0:
            # Block diagonal: exact leaf updates only.
            for k in T.leaves.tolist():
                Wk = W[lo[k]:hi[k]]
                Rk = self._R[k]
                M = Rk @ Rk.T + (Wk @ G) @ Wk.T
                F._R[k] = _safe_chol((M + M.T) / 2)
            for k in T.internal.tolist():
                F._U[k] = F._Q[k] = F._S[k] = None
                F._A[k] = F._B[k] = F._C[k] = None
            return F

        # Column layout of X: W (p columns), then one group per depth with
        # the maximum old rank at that depth. cend[d] = number of columns
        # relevant to a node at depth d (W + strict ancestors).
        rold = self.ranks()
        rmaxd = np.zeros(T.height + 1, dtype=int)
        np.maximum.at(rmaxd, T.depth, rold)
        cend = (p + np.concatenate(([0], np.cumsum(rmaxd)))).tolist()
        X = np.zeros((n, cend[-1]))
        X[:, :p] = W
        for k in T.internal.tolist():
            if rold[k] > 0:
                c0 = cend[depth[k]]
                X[lo[k]:mid[k], c0:c0 + rold[k]] = self._U[k]
                X[mid[k]:hi[k], c0:c0 + rold[k]] = self._Q[k] * self._S[k]

        # Parallel: cut the tree into independent subtrees (disjoint rows of
        # X), processed by a thread pool; the nodes above the cut are
        # handled serially before (top-down) and after (bottom-up).
        nw = 1 if workers is None else int(workers)
        tasks, above = _subtree_cut(T, 2 * nw) if nw > 1 else ([], None)
        if above is None:
            above = list(range(T.nnodes))
        args = (self, F, X, G, opt, cend, p)

        # 1. Top-down sweep with the old factor (parents first).
        _top_down(reversed(above), *args)
        # 2. Subtrees below the cut: both sweeps.
        if tasks:
            from concurrent.futures import ThreadPoolExecutor

            def run(k):
                ids = range(int(T.first[k]), k + 1)
                _top_down(reversed(ids), *args)
                _bottom_up(ids, *args)

            with ThreadPoolExecutor(max_workers=nw) as pool:
                list(pool.map(run, tasks))
        # 3. Bottom-up sweep: leaf updates, compression, new inv(Et_k).
        _bottom_up(above, *args)
        return F

    # ------------------------------------------------------------------
    @classmethod
    def from_matrix(cls, A, tree, *, max_rank: float = 10,
                    rank_tol: float = 0.0, delta: float = 1e-2,
                    robustness: str = "scale",
                    options: Optional[CompressionOptions] = None
                    ) -> "HodlrCholesky":
        """HODLR approximation of a dense symmetric positive definite matrix.

        Computes the positive definite HODLR approximation of Section 4.2 of
        the paper: leaf blocks are kept exactly, and the scaled off-diagonal
        blocks ``L_i^{-1} A_ij L_j^{-T}`` are replaced by their truncated SVD
        (after scaling or clipping the singular values). Accepts the
        compression options of :meth:`update`. Requires ``O(n^2)`` memory and
        is intended for testing and small problems.

        Parameters
        ----------
        A : array_like, shape (n, n)
        tree : Tree or int
        """
        opt = options if options is not None else CompressionOptions(
            max_rank, rank_tol, delta, robustness)
        if np.ndim(tree) == 0 and not isinstance(tree, Tree):
            tree = hodlr_tree(int(tree))
        A = np.asarray(A, dtype=float)
        if A.shape != (tree.n, tree.n):
            raise ValueError(f"A must be {tree.n} x {tree.n}")
        if tree.perm is not None:
            A = A[np.ix_(tree.perm, tree.perm)]
        A = (A + A.T) / 2
        F = cls(tree, 1.0)
        lo, hi, mid, isleaf, _, _ = tree._lists
        for k in range(tree.nnodes):
            if isleaf[k]:
                F._R[k] = _safe_chol(A[lo[k]:hi[k], lo[k]:hi[k]])
                continue
            if opt.max_rank == 0:
                continue
            X = _solve_L(F, A[lo[k]:mid[k], mid[k]:hi[k]].copy(),
                         int(tree.left[k]))
            X = _solve_L(F, np.ascontiguousarray(X.T),
                         int(tree.right[k])).T
            Ub, sb, Vbt = _svd(X)
            sv, rk = _truncate(sb, opt, mid[k] - lo[k], hi[k] - mid[k])
            if rk > 0:
                F._U[k] = np.ascontiguousarray(Ub[:, :rk])
                F._Q[k] = np.ascontiguousarray(Vbt[:rk].T)
                F._S[k], F._A[k], F._B[k], F._C[k] = _node_scalars(sv)
        return F


# ======================================================================
# Helpers
# ======================================================================

def _svd(M):
    """Thin SVD (gesdd, falling back to gesvd)."""
    try:
        return svd(M, full_matrices=False, check_finite=False)
    except np.linalg.LinAlgError:
        return svd(M, full_matrices=False, check_finite=False,
                   lapack_driver="gesvd")


def _truncate(sv, opt: CompressionOptions, ni: int, nj: int):
    """Robustness (scale/clip) followed by rank selection."""
    if sv.size == 0 or not sv[0] > 0:
        return sv[:0], 0
    smax = 1.0 - opt.delta
    if sv[0] > smax:
        if opt.robustness == "clip":
            sv = np.minimum(sv, smax)
        else:
            sv = sv * (smax / sv[0])
    # Discard numerically zero singular values (the scaled block has norm
    # < 1, so an absolute threshold is meaningful) and apply the rank cap.
    keep = int(np.count_nonzero(sv > max(opt.rank_tol * sv[0], max(ni, nj) * _EPS)))
    rk = int(min(keep, opt.max_rank, ni, nj))
    return sv[:rk], rk


def _node_scalars(s):
    s = np.array(s, dtype=float)
    cs = np.sqrt((1.0 - s) * (1.0 + s))       # sqrt(1 - s^2), accurate near 1
    return s, 1.0 - cs, 1.0 / cs - 1.0, s / cs


def _trsolve(R, B, trans=0):
    """Solve R X = B (trans=0) or R^T X = B (trans=1), R lower triangular.

    Calls LAPACK directly: for the many small leaf blocks the overhead of
    scipy.linalg.solve_triangular dominates. R should be Fortran-ordered.
    """
    X, info = dtrtrs(R, B, lower=1, trans=trans)
    if info != 0:
        raise np.linalg.LinAlgError("singular leaf factor")
    return X


def _safe_chol(M):
    """Lower Cholesky factor (Fortran-ordered) with a diagonal shift fallback."""
    try:
        return np.asfortranarray(np.linalg.cholesky(M))
    except np.linalg.LinAlgError:
        pass
    m = M.shape[0]
    shift = max(_EPS * np.linalg.norm(M, 1), np.finfo(float).tiny) * m
    I = np.eye(m)
    while True:
        try:
            R = np.linalg.cholesky(M + shift * I)
            break
        except np.linalg.LinAlgError:
            shift *= 10
    warnings.warn("leaf block was not numerically positive definite; "
                  "added a diagonal shift", RuntimeWarning, stacklevel=3)
    return np.asfortranarray(R)


# ----------------------------------------------------------------------
# Fused update sweeps (see HodlrCholesky.update). Both operate in place on
# the rows of X owned by the given nodes, so disjoint subtrees can be
# processed concurrently.
# ----------------------------------------------------------------------

def _subtree_cut(T, min_tasks):
    """Split the tree into independent subtrees for parallel work.

    Returns ``(tasks, above)``: ``tasks`` are the roots of disjoint subtrees
    that together cover all rows (the nodes at the shallowest depth with at
    least ``min_tasks`` nodes, plus leaves above that depth); ``above`` lists
    the remaining (ancestor) nodes in post-order. If no depth qualifies,
    returns ``([], None)``.
    """
    counts = np.bincount(T.depth)
    ok = np.flatnonzero(counts >= min_tasks)
    if ok.size == 0 or ok[0] == 0:
        return [], None
    dc = ok[0]
    is_task = (T.depth == dc) | (T.isleaf & (T.depth < dc))
    tasks = np.flatnonzero(is_task).tolist()
    above = np.flatnonzero((T.depth < dc) & ~T.isleaf).tolist()
    return tasks, above


def _top_down(ids, old, new, X, G, opt, cend, p):
    """Apply the old E_k (ids in reverse post-order) to the ancestor columns."""
    lo, hi, mid, isleaf, depth, _ = old.tree._lists
    for k in ids:
        S = old._S[k]
        if isleaf[k] or S is None:
            continue
        c = cend[depth[k]]
        if c <= p:
            continue
        Xi = X[lo[k]:mid[k], p:c]
        Xj = X[mid[k]:hi[k], p:c]
        Qk = old._Q[k]
        Xj += Qk @ (S[:, None] * (old._U[k].T @ Xi)
                    - old._A[k][:, None] * (Qk.T @ Xj))


def _bottom_up(ids, old, new, X, G, opt, cend, p):
    """Leaf updates, compression and new inv(Et_k) (ids in post-order)."""
    T = old.tree
    lo, hi, mid, isleaf, depth, _ = T._lists
    for k in ids:
        c = cend[depth[k]]                      # W columns + ancestor columns
        if isleaf[k]:
            r = slice(lo[k], hi[k])
            Ro = old._R[k]
            Wk = X[r, :p]
            M = Ro @ Ro.T + (Wk @ G) @ Wk.T
            Rn = _safe_chol((M + M.T) / 2)
            rhs = np.concatenate((Wk, Ro @ X[r, p:c]), axis=1)
            X[r, :c] = _trsolve(Rn, rhs)
            new._R[k] = Rn
            continue
        ri = slice(lo[k], mid[k])
        rj = slice(mid[k], hi[k])
        rold = 0 if old._S[k] is None else old._S[k].size
        own = slice(c, c + rold)
        Z = np.concatenate((X[ri, own], X[ri, :p] @ G), axis=1)
        Y = np.concatenate((X[rj, own], X[rj, :p]), axis=1)
        Qz, Rz = qr(Z, mode="economic", check_finite=False)
        Qy, Ry = qr(Y, mode="economic", check_finite=False)
        Ub, sb, Vbt = _svd(Rz @ Ry.T)
        sv, rk = _truncate(sb, opt, mid[k] - lo[k], hi[k] - mid[k])
        if rk == 0:
            new._U[k] = new._Q[k] = new._S[k] = None
            new._A[k] = new._B[k] = new._C[k] = None
            continue
        Uk = Qz @ Ub[:, :rk]
        Qk = Qy @ Vbt[:rk].T
        Sk, Ak, Bk, Ck = _node_scalars(sv)
        new._U[k], new._Q[k], new._S[k] = Uk, Qk, Sk
        new._A[k], new._B[k], new._C[k] = Ak, Bk, Ck
        if k != T.root:
            # X[rows of k, :c] <- inv(Et_k) X[rows of k, :c]
            c1 = Uk.T @ X[ri, :c]
            c2 = Qk.T @ X[rj, :c]
            X[rj, :c] += Qk @ (Bk[:, None] * c2 - Ck[:, None] * c1)


# ----------------------------------------------------------------------
# Kernels. Each applies an operator restricted to the subtree rooted at
# node `root` to X (in place), whose rows are the index range
# lo[root]:hi[root]. Post-order (first[root]..root) visits children
# before parents; reverse post-order visits parents before children.
# ----------------------------------------------------------------------

def _kernel(fn, F, X):
    X = np.array(X, dtype=float)              # copy
    if X.shape[0] != F.tree.n:
        raise ValueError(f"expected {F.tree.n} rows, got {X.shape[0]}")
    if X.ndim == 1:
        return fn(F, X[:, None], F.tree.root)[:, 0]
    return fn(F, X, F.tree.root)


def _mul_L(F, X, root):
    # X <- L X,  L = D E_deep ... E_root  (apply E_root first).
    lo, hi, mid, isleaf, _, first = F.tree._lists
    off = lo[root]
    R, U, Q, S, A = F._R, F._U, F._Q, F._S, F._A
    for k in range(root, first[root] - 1, -1):
        if isleaf[k]:
            r = slice(lo[k] - off, hi[k] - off)
            X[r] = R[k] @ X[r]
        elif S[k] is not None:
            Xi = X[lo[k] - off:mid[k] - off]
            Xj = X[mid[k] - off:hi[k] - off]
            Qk = Q[k]
            # E_k = [I 0; Q S U^T  Lambda]
            Xj += Qk @ (S[k][:, None] * (U[k].T @ Xi)
                        - A[k][:, None] * (Qk.T @ Xj))
    return X


def _mul_Lt(F, X, root):
    # X <- L^T X = E_root^T ... E_deep^T D^T X  (apply D^T first).
    lo, hi, mid, isleaf, _, first = F.tree._lists
    off = lo[root]
    R, U, Q, S, A = F._R, F._U, F._Q, F._S, F._A
    for k in range(first[root], root + 1):
        if isleaf[k]:
            r = slice(lo[k] - off, hi[k] - off)
            X[r] = R[k].T @ X[r]
        elif S[k] is not None:
            Xi = X[lo[k] - off:mid[k] - off]
            Xj = X[mid[k] - off:hi[k] - off]
            Qk = Q[k]
            # E_k^T = [I  U S Q^T; 0  Lambda]
            c = Qk.T @ Xj
            Xi += U[k] @ (S[k][:, None] * c)
            Xj -= Qk @ (A[k][:, None] * c)
    return X


def _solve_L(F, X, root):
    # X <- L^{-1} X = inv(E_root) ... inv(E_deep) inv(D) X.
    lo, hi, mid, isleaf, _, first = F.tree._lists
    off = lo[root]
    R, U, Q, B, C = F._R, F._U, F._Q, F._B, F._C
    for k in range(first[root], root + 1):
        if isleaf[k]:
            r = slice(lo[k] - off, hi[k] - off)
            X[r] = _trsolve(R[k], X[r])
        elif B[k] is not None:
            Xi = X[lo[k] - off:mid[k] - off]
            Xj = X[mid[k] - off:hi[k] - off]
            Qk = Q[k]
            # inv(E_k) = [I 0; -inv(Lambda) Q S U^T  inv(Lambda)]
            c1 = U[k].T @ Xi
            c2 = Qk.T @ Xj
            Xj += Qk @ (B[k][:, None] * c2 - C[k][:, None] * c1)
    return X


def _solve_Lt(F, X, root):
    # X <- L^{-T} X = inv(D^T) inv(E_deep^T) ... inv(E_root^T) X.
    lo, hi, mid, isleaf, _, first = F.tree._lists
    off = lo[root]
    R, U, Q, B, C = F._R, F._U, F._Q, F._B, F._C
    for k in range(root, first[root] - 1, -1):
        if isleaf[k]:
            r = slice(lo[k] - off, hi[k] - off)
            X[r] = _trsolve(R[k], X[r], trans=1)
        elif B[k] is not None:
            Xi = X[lo[k] - off:mid[k] - off]
            Xj = X[mid[k] - off:hi[k] - off]
            Qk = Q[k]
            # inv(E_k^T) = [I  -U S Q^T inv(Lambda); 0  inv(Lambda)]
            c = Qk.T @ Xj
            Xi -= U[k] @ (C[k][:, None] * c)
            Xj += Qk @ (B[k][:, None] * c)
    return X
