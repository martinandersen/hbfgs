"""H-BFGS vs L-BFGS on l2-regularized logistic regression (Section 6.2).

    minimize  (1/N) sum_i log(1 + exp(-b_i a_i' x)) + (lambda/2) ||x||^2

The features are synthetic 32 x 32 "images" (smooth random fields), so
neighbouring pixels are strongly correlated, as for the cifar-10 and stl-10
experiments of the paper. The variables (pixels) are clustered by their 2-D
coordinates with ``cluster_tree``. A small regularization parameter makes
the problem ill-conditioned.

On this synthetic problem all methods need a similar number of iterations
(about 300-350 to ||g||_inf <= 1e-7; H-BFGS-i about 530), and the
cheaper L-BFGS iterations win in time. The off-diagonal rank (r = 10, 20)
reduces the iteration count slightly compared with r = 0, at the cost of
more function evaluations per iteration.

Usage:  python logistic_regression.py [--plot]
"""

import sys

import numpy as np

from hbfgs import cluster_tree, hbfgs, lbfgs


def logreg(x, A, b, lam):
    N = A.shape[0]
    z = -b * (A @ x)
    # log(1 + exp(z)) computed stably
    f = np.sum(np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z)))) / N + 0.5 * lam * (x @ x)
    sig = 0.5 * (1 + np.tanh(0.5 * z))           # 1 / (1 + exp(-z)), stable
    g = A.T @ (-b * sig) / N + lam * x
    return f, g


def main(plot=False):
    rng = np.random.default_rng(2)
    side, N, lam = 32, 4000, 1e-6
    n = side ** 2
    I, J = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    P = np.column_stack([I.ravel(), J.ravel()]).astype(float)
    # Smooth random images: white noise filtered with a Gaussian kernel.
    sq = np.sum(P ** 2, axis=1)
    Kf = np.exp(-np.maximum(sq[:, None] + sq[None, :] - 2 * P @ P.T, 0) / (2 * 2 ** 2))
    A = rng.standard_normal((N, n)) @ Kf
    A /= A.std(axis=0, ddof=1)
    xtrue = Kf @ rng.standard_normal(n)
    b = np.sign(A @ xtrue / np.sqrt(n) + 0.5 * rng.standard_normal(N))

    x0 = np.zeros(n)
    tree = cluster_tree(P, leaf_size=128)
    stop = dict(gtol=1e-7, maxiter=5000, args=(A, b, lam))
    runs = {
        "L-BFGS  m=10": lambda: lbfgs(logreg, x0, memory=10, **stop),
        "L-BFGS  m=40": lambda: lbfgs(logreg, x0, memory=40, **stop),
        "H-BFGS  m=10 r=0": lambda: hbfgs(logreg, x0, memory=10, max_rank=0, tree=tree, **stop),
        "H-BFGS  m=10 r=10": lambda: hbfgs(logreg, x0, memory=10, max_rank=10, tree=tree, **stop),
        "H-BFGS  m=10 r=20": lambda: hbfgs(logreg, x0, memory=10, max_rank=20, tree=tree, **stop),
        "H-BFGS-i m=10 r=10": lambda: hbfgs(logreg, x0, memory=10, max_rank=10, tree=tree,
                                            variant="inverse", **stop),
    }

    print(f"{'method':<20} {'iters':>7} {'fevals':>7} {'time':>8} {'MB':>8} {'f':>14}")
    results = {}
    for label, run in runs.items():
        res = run()
        mem = res.history["memory_mb"].max(initial=0)
        print(f"{label:<20} {res.nit:7d} {res.nfev:7d} {res.time:8.2f} "
              f"{mem:8.2f} {res.fun:14.6e}")
        results[label] = res

    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        for label, res in results.items():
            ax.semilogy(res.history["grad_norm"], label=label)
        ax.set_xlabel("iteration")
        ax.set_ylabel(r"$\|\nabla f(x_k)\|_\infty$")
        ax.set_title("Regularized logistic regression")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        plt.show()


if __name__ == "__main__":
    main(plot="--plot" in sys.argv)
