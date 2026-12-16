"""Binary cluster trees that define HODLR block partitions.

A :class:`Tree` describes a recursive bisection of the index set
``0, ..., n-1`` (after an optional permutation). Every node ``k`` owns the
contiguous index range ``lo[k]:hi[k]`` (half-open, in the permuted ordering);
an internal node is split at ``mid[k]`` into the children ``lo[k]:mid[k]`` and
``mid[k]:hi[k]``.

Nodes are numbered in **post-order** (children before parents), so that

* children always have smaller ids than their parent,
* the root is node ``nnodes - 1``, and
* the subtree rooted at node ``k`` is the contiguous id range
  ``first[k], ..., k``.

The HODLR kernels in :mod:`hbfgs.hodlr` rely on these properties: products
with the generalized Cholesky factor and its inverse are single loops over a
range of node ids.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import numpy as np

__all__ = ["Tree", "hodlr_tree", "cluster_tree", "tree_from_splitter"]


class Tree:
    """Post-ordered binary cluster tree (see the module docstring).

    Trees are normally created with :func:`hodlr_tree` or
    :func:`cluster_tree`. All attributes are read-only NumPy arrays (or
    ints) and must not be modified.

    Attributes
    ----------
    n : int
        Number of variables.
    nnodes : int
        Number of nodes.
    root : int
        Id of the root node (``nnodes - 1``).
    lo, hi : ndarray of int
        Node ``k`` owns the indices ``lo[k]:hi[k]`` (permuted ordering).
    mid : ndarray of int
        Split point of internal nodes (children ``lo:mid`` and ``mid:hi``);
        ``-1`` for leaves.
    left, right : ndarray of int
        Child ids; ``-1`` for leaves.
    first : ndarray of int
        The subtree of node ``k`` consists of the ids ``first[k]..k``.
    isleaf : ndarray of bool
        Leaf indicator.
    depth : ndarray of int
        Depth of each node (the root has depth 0).
    height : int
        Maximum depth.
    leaves, internal : ndarray of int
        Ids of leaf and internal nodes (in post-order).
    perm, iperm : ndarray of int or None
        Optional permutation of ``0..n-1`` and its inverse. The tree then
        describes the HODLR structure of the symmetrically permuted matrix
        ``B[perm][:, perm]``. ``None`` means the identity.
    """

    __slots__ = ("n", "nnodes", "root", "lo", "hi", "mid", "left", "right",
                 "first", "isleaf", "depth", "height", "leaves", "internal",
                 "perm", "iperm", "_lists")

    def __init__(self, lo, hi, left, right, depth, perm=None):
        lo = np.asarray(lo, dtype=np.intp)
        hi = np.asarray(hi, dtype=np.intp)
        left = np.asarray(left, dtype=np.intp)
        right = np.asarray(right, dtype=np.intp)
        depth = np.asarray(depth, dtype=np.intp)
        nn = lo.size
        isleaf = left < 0
        first = np.arange(nn, dtype=np.intp)
        for k in range(nn):           # children precede parents
            if not isleaf[k]:
                first[k] = first[left[k]]
        mid = np.full(nn, -1, dtype=np.intp)
        mid[~isleaf] = hi[left[~isleaf]]

        self.n = int(hi[-1] - lo[-1])
        self.nnodes = nn
        self.root = nn - 1
        self.lo, self.hi, self.mid = lo, hi, mid
        self.left, self.right = left, right
        self.first = first
        self.isleaf = isleaf
        self.depth = depth
        self.height = int(depth.max())
        self.leaves = np.flatnonzero(isleaf)
        self.internal = np.flatnonzero(~isleaf)
        self.perm = None
        self.iperm = None
        for a in (lo, hi, mid, left, right, first, isleaf, depth):
            a.flags.writeable = False
        # Plain Python lists for fast scalar access in the kernels.
        self._lists = (lo.tolist(), hi.tolist(), mid.tolist(),
                       isleaf.tolist(), depth.tolist(), first.tolist())
        if perm is not None:
            self._set_perm(perm)

    def _set_perm(self, perm):
        perm = np.asarray(perm).ravel()
        n = self.n
        if perm.size != n or not np.issubdtype(perm.dtype, np.integer):
            raise ValueError(f"perm must be a permutation of 0..{n - 1}")
        perm = perm.astype(np.intp)
        if not np.array_equal(np.sort(perm), np.arange(n)):
            raise ValueError(f"perm must be a permutation of 0..{n - 1}")
        if np.array_equal(perm, np.arange(n)):
            self.perm = self.iperm = None
            return
        iperm = np.empty(n, dtype=np.intp)
        iperm[perm] = np.arange(n)
        perm.flags.writeable = False
        iperm.flags.writeable = False
        self.perm, self.iperm = perm, iperm

    def with_perm(self, perm) -> "Tree":
        """Return a copy of the tree with the permutation ``perm`` attached."""
        return Tree(self.lo, self.hi, self.left, self.right, self.depth, perm)

    @property
    def leaf_sizes(self) -> np.ndarray:
        """Number of indices in each leaf (in post-order)."""
        return self.hi[self.leaves] - self.lo[self.leaves]

    def subtree(self, k: int) -> range:
        """Node ids of the subtree rooted at node ``k`` (post-order)."""
        return range(int(self.first[k]), int(k) + 1)

    def __repr__(self):
        sz = self.leaf_sizes
        return (f"Tree(n={self.n}, nnodes={self.nnodes}, leaves={sz.size}, "
                f"leaf sizes {sz.min()}..{sz.max()}, height={self.height}, "
                f"perm={'yes' if self.perm is not None else 'no'})")


Splitter = Callable[[int, int, int], Optional[int]]


def tree_from_splitter(n: int, splitter: Splitter) -> Tree:
    """Build a post-ordered binary tree over ``0..n-1`` from a split rule.

    Parameters
    ----------
    n : int
        Number of indices.
    splitter : callable
        ``mid = splitter(lo, hi, depth)`` is called once for every node, in
        pre-order, with the half-open index range ``lo:hi`` of the node and
        its depth (the root has depth 0). It returns ``None`` (the node is a
        leaf) or an integer ``lo < mid < hi``; the node then gets the
        children ``lo:mid`` and ``mid:hi``.
    """
    n = int(n)
    if n < 1:
        raise ValueError("n must be positive")
    LO, HI, LEFT, RIGHT, DEPTH = [], [], [], [], []

    def visit(a, b, d):
        m = splitter(a, b, d)
        if m is None:
            l = r = -1
        else:
            if m != int(m) or not (a < m < b):
                raise ValueError(f"invalid split {m} for index range {a}:{b}")
            m = int(m)
            l = visit(a, m, d + 1)
            r = visit(m, b, d + 1)
        LO.append(a); HI.append(b); LEFT.append(l); RIGHT.append(r)
        DEPTH.append(d)
        return len(LO) - 1

    visit(0, n, 0)
    return Tree(LO, HI, LEFT, RIGHT, DEPTH)


def hodlr_tree(size: Union[int, Sequence[int]], leaf_size: int = 128,
               perm=None) -> Tree:
    """Balanced binary cluster tree that defines an HODLR block partition.

    Parameters
    ----------
    size : int or sequence of int
        If an integer ``n``: index ranges are split recursively into two
        halves (the first half gets the extra index when the size is odd)
        until a block has at most ``leaf_size`` indices.

        If a sequence of block sizes (length > 1): these blocks are used
        exactly as leaves, i.e. leaf ``j`` holds ``size[j]`` consecutive
        variables, and they are merged in a balanced binary tree. This is
        useful when the variables have a natural grouping, e.g. the layers
        of a neural network: ``hodlr_tree([256] * 32)``.
    leaf_size : int, optional
        Maximum leaf size for the balanced tree (default 128). Ignored for
        block sizes.
    perm : array_like of int, optional
        Permutation of ``0..n-1``. The tree then describes the HODLR
        structure of the symmetrically permuted Hessian ``B[perm][:, perm]``.
        Permutations are applied internally by
        :class:`~hbfgs.HodlrCholesky`; the optimizer always works with the
        variables in their original order.

    Returns
    -------
    Tree

    Examples
    --------
    >>> t = hodlr_tree(1000, leaf_size=64)
    >>> len(t.leaves), t.height
    (16, 4)
    """
    if np.ndim(size) == 0:
        n = int(size)
        nmax = int(leaf_size)
        if nmax < 1:
            raise ValueError("leaf_size must be positive")

        def split(a, b, d):
            ln = b - a
            if ln > nmax and ln > 1:
                return a + (ln + 1) // 2
            return None

        tree = tree_from_splitter(n, split)
    else:
        blocks = np.asarray(size).ravel()
        if blocks.size == 0 or np.any(blocks < 1) or np.any(blocks != np.round(blocks)):
            raise ValueError("block sizes must be positive integers")
        edges = np.concatenate(([0], np.cumsum(blocks.astype(np.intp))))
        where = {int(e): j for j, e in enumerate(edges)}

        def split(a, b, d):
            ja, jb = where[a], where[b]        # blocks ja..jb-1
            nb = jb - ja
            if nb <= 1:
                return None
            return int(edges[ja + (nb + 1) // 2])

        tree = tree_from_splitter(int(edges[-1]), split)

    if perm is not None:
        tree._set_perm(perm)
    return tree


def cluster_tree(Z, leaf_size: int = 128, max_iter: int = 50) -> Tree:
    """Cluster tree and variable ordering from recursive 2-means.

    Builds a binary cluster tree for ``n`` variables with coordinates ``Z``
    (an ``n x d`` array; row ``i`` describes variable ``i``) by recursively
    splitting the variables into two clusters with k-means (k = 2) until a
    cluster has at most ``leaf_size`` variables. The returned tree carries a
    permutation (``tree.perm``) that makes every cluster a contiguous index
    range, so variables that are close in ``Z`` end up in the same diagonal
    blocks of the HODLR seed matrix.

    This is the clustering used in the numerical experiments of the H-BFGS
    paper (kernel ridge regression, image data), where it exposes the
    hierarchical low-rank structure of the Hessian.

    The method is deterministic (farthest-point initialization). If a split
    degenerates (e.g. all points coincide), the cluster is instead split in
    two halves after sorting along the direction of largest spread.

    Parameters
    ----------
    Z : array_like, shape (n, d) or (n,)
        Coordinates of the variables.
    leaf_size : int, optional
        Maximum leaf size (default 128).
    max_iter : int, optional
        Maximum number of Lloyd iterations per split (default 50).

    Returns
    -------
    Tree

    Examples
    --------
    Variables are the pixels of a 32 x 32 image:

    >>> I, J = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    >>> t = cluster_tree(np.column_stack([I.ravel(), J.ravel()]), leaf_size=64)
    """
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z[:, None]
    if Z.ndim != 2 or Z.shape[0] == 0:
        raise ValueError("Z must be a nonempty (n, d) array")
    n = Z.shape[0]
    nmax = int(leaf_size)
    perm = np.arange(n)

    def split(a, b, d):
        ln = b - a
        if ln <= nmax or ln < 2:
            return None
        idx = perm[a:b].copy()
        P = Z[idx]
        lab = _two_means(P, max_iter)
        n1 = int(lab.sum())
        if n1 == 0 or n1 == ln:
            # Degenerate clustering: split in halves along the largest spread.
            dim = int(np.argmax(P.max(axis=0) - P.min(axis=0)))
            order = np.argsort(P[:, dim], kind="stable")
            lab = np.zeros(ln, dtype=bool)
            lab[order[:(ln + 1) // 2]] = True
            n1 = int(lab.sum())
        perm[a:b] = np.concatenate((idx[lab], idx[~lab]))
        return a + n1

    tree = tree_from_splitter(n, split)
    tree._set_perm(perm)
    return tree


def _two_means(P, max_iter):
    """Lloyd's algorithm with k = 2; returns boolean cluster labels."""
    mu = P.mean(axis=0)
    c1 = P[np.argmax(((P - mu) ** 2).sum(axis=1))]
    c2 = P[np.argmax(((P - c1) ** 2).sum(axis=1))]
    lab = np.ones(P.shape[0], dtype=bool)
    for it in range(max_iter):
        # ||p - c1||^2 <= ||p - c2||^2  <=>  2 p.(c2 - c1) <= |c2|^2 - |c1|^2
        newlab = 2.0 * (P @ (c2 - c1)) <= (c2 @ c2 - c1 @ c1)
        if it > 0 and np.array_equal(newlab, lab):
            break
        lab = newlab
        if not lab.any() or lab.all():
            break
        c1 = P[lab].mean(axis=0)
        c2 = P[~lab].mean(axis=0)
    return lab
