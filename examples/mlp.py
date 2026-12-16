"""H-BFGS vs L-BFGS on a deep multilayer perceptron (Section 6.3).

Mean squared error training of an MLP with L = 2**k tanh layers of 16 x 16
weights (n = 256 L parameters) on synthetic teacher-student data. The HODLR
tree follows the layer structure: one 256-parameter leaf per layer, combined
in a balanced binary tree.

The paper uses k = 5 and N = 32000 (n = 8192); the defaults here are smaller
(k = 4, N = 8000, at most 1000 iterations); the example then runs in a few
minutes.

Outcome of this script (1000 iterations):

    method                  fevals   final f
    L-BFGS m=20               1063   2.27e-04
    L-BFGS m=100              1010   1.42e-04
    H-BFGS m=20 M=100 r=0     2557   9.08e-05
    H-BFGS m=20 M=100 r=10    2679   8.80e-05
    H-BFGS m=50 M=400 r=0     2060   7.71e-05

With the same iteration budget H-BFGS reaches a lower loss than L-BFGS. It
uses 2-3 function evaluations per iteration, while L-BFGS usually accepts the
unit step, so compare per function evaluation as well.

Usage:  python mlp.py [--plot] [k N maxiter]
"""

import sys

from hbfgs import hbfgs, hodlr_tree, lbfgs
from mlp_problem import mlp_problem


def main(k=4, N=8000, maxiter=1000, plot=False):
    prob = mlp_problem(k, N, seed=123, activation="tanh")
    n = prob.p
    print(f"MLP with L = {prob.L} layers, n = {n} parameters, N = {N} samples")

    tree = hodlr_tree([256] * prob.L)              # one leaf per layer
    stop = dict(gtol=1e-6, maxiter=maxiter)
    f, x0 = prob.eval, prob.theta0
    runs = {
        "L-BFGS m=20": lambda: lbfgs(f, x0, memory=20, **stop),
        "L-BFGS m=100": lambda: lbfgs(f, x0, memory=100, **stop),
        "H-BFGS m=20 M=100 r=0": lambda: hbfgs(f, x0, memory=20, reset_interval=100,
                                               max_rank=0, tree=tree, **stop),
        "H-BFGS m=20 M=100 r=10": lambda: hbfgs(f, x0, memory=20, reset_interval=100,
                                                max_rank=10, tree=tree, **stop),
        "H-BFGS m=50 M=400 r=0": lambda: hbfgs(f, x0, memory=50, reset_interval=400,
                                               max_rank=0, tree=tree, **stop),
    }

    print(f"{'method':<24} {'iters':>7} {'fevals':>7} {'time':>8} {'MB':>8} {'f':>14}")
    results = {}
    for label, run in runs.items():
        res = run()
        mem = res.history["memory_mb"].max(initial=0)
        print(f"{label:<24} {res.nit:7d} {res.nfev:7d} {res.time:8.2f} "
              f"{mem:8.2f} {res.fun:14.6e}")
        results[label] = res

    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        for label, res in results.items():
            ax.semilogy(res.history["fun"], label=label)
        ax.set_xlabel("iteration")
        ax.set_ylabel(r"$f(\theta_k)$")
        ax.set_title(f"MLP training, n = {n}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        plt.show()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--plot"]
    kw = dict(zip(("k", "N", "maxiter"), map(int, args)))
    main(plot="--plot" in sys.argv, **kw)
