"""H-BFGS on a kernel ridge regression problem (Section 6.1 of the paper).

    minimize  0.5 * x' (K + alpha I) x - y' x

where K is a Gaussian kernel matrix (length scale h = 0.5) for n points
drawn uniformly from the unit cube. The Hessian K + alpha I has hierarchical
low-rank structure only if the variables are ordered so that nearby points
are close in the ordering. We compare the natural (random) ordering with a
recursive 2-means clustering (``cluster_tree``), for off-diagonal ranks
r = 0, 5, 10, and L-BFGS.

Outcome of this script (iterations to ||g||_inf <= 1e-4):

                  r = 0    r = 5    r = 10      L-BFGS (m = 10): 1386
    natural        1265     1595     1525
    clustered      1780      860      313

With the clustered ordering the off-diagonal rank pays off strongly. With
the natural ordering the effect is erratic, since the off-diagonal blocks
are not low rank: a small rank r > 0 can then even be slower than r = 0,
because truncating a block that is not low rank gives a poor approximation
of the coupling.

Usage:  python kernel_ridge.py [--plot]
"""

import sys

import numpy as np

from hbfgs import cluster_tree, hbfgs, hodlr_tree, lbfgs


def main(plot=False):
    rng = np.random.default_rng(1)
    n, d, h, alpha = 4000, 3, 0.5, 1e-2
    Z = rng.random((n, d))
    sq = np.sum(Z ** 2, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0)
    H = np.exp(-D2 / (2 * h ** 2)) + alpha * np.eye(n)       # Hessian
    yv = rng.standard_normal(n)

    def fun(x):
        Hx = H @ x
        return 0.5 * x @ Hx - yv @ x, Hx - yv

    x0 = np.zeros(n)
    trees = {"natural": hodlr_tree(n, leaf_size=128),
             "clustered": cluster_tree(Z, leaf_size=128)}
    common = dict(memory=10, reset_interval=200, delta=1e-2, gtol=1e-4,
                  maxiter=4000)

    results = {}
    print(f"{'ordering':<10} {'r':>4} {'iters':>8} {'time':>8} {'MB':>8}")
    for name, tree in trees.items():
        for r in (0, 5, 10):
            res = hbfgs(fun, x0, max_rank=r, tree=tree, **common)
            mem = res.history["memory_mb"].max(initial=0)
            print(f"{name:<10} {r:4d} {res.nit:8d} {res.time:8.2f} {mem:8.1f}")
            results[f"{name}, r = {r}"] = res
    res = lbfgs(fun, x0, memory=10, gtol=1e-4, maxiter=4000)
    print(f"{'L-BFGS':<10} {'-':>4} {res.nit:8d} {res.time:8.2f}")
    results["L-BFGS, m = 10"] = res

    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        for label, res in results.items():
            ax.semilogy(res.history["grad_norm"], label=label,
                        ls="--" if label.startswith("natural") else "-")
        ax.set_xlabel("iteration")
        ax.set_ylabel(r"$\|\nabla f(x_k)\|_\infty$")
        ax.set_title("H-BFGS on kernel ridge regression")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        plt.show()


if __name__ == "__main__":
    main(plot="--plot" in sys.argv)
