"""H-BFGS: a quasi-Newton method with hierarchical off-diagonal low-rank
(HODLR) Hessian approximations.

Main entry points
-----------------
hbfgs             H-BFGS solver (Hessian and inverse-Hessian variants)
lbfgs             Reference L-BFGS with the same interface
HodlrCholesky     Positive definite HODLR matrix B = L L^T (multiply, solve,
                  compressed low-rank update, ...)
hodlr_tree        Balanced cluster tree, or a tree over given blocks
cluster_tree      Cluster tree and ordering from recursive 2-means

Reference
---------
F. H. Pedersen and M. S. Andersen, "H-BFGS: a quasi-Newton method with
hierarchical off-diagonal low rank Hessian approximations", Optimization,
2026. doi:10.1080/02331934.2026.2695716
"""

from .hodlr import CompressionOptions, HodlrCholesky
from .solvers import hbfgs, lbfgs
from .tree import Tree, cluster_tree, hodlr_tree, tree_from_splitter

__version__ = "0.1.0"

__all__ = ["hbfgs", "lbfgs", "HodlrCholesky", "CompressionOptions", "Tree",
           "hodlr_tree", "cluster_tree", "tree_from_splitter"]
