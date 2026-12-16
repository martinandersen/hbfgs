<p align="center">
  <img src="docs/banner.svg" alt="H-BFGS: quasi-Newton optimization with hierarchical off-diagonal low-rank Hessian approximations" width="100%">
</p>

# H-BFGS for Python

A NumPy/SciPy implementation of **H-BFGS**, a quasi-Newton method with
hierarchical off-diagonal low-rank (HODLR) Hessian approximations:

> F. H. Pedersen and M. S. Andersen, *H-BFGS: a quasi-Newton method with
> hierarchical off-diagonal low rank Hessian approximations*, Optimization, 2026.
> [doi:10.1080/02331934.2026.2695716](https://www.tandfonline.com/doi/full/10.1080/02331934.2026.2695716)

H-BFGS is L-BFGS with a richer seed matrix. Instead of throwing away old
curvature pairs, it periodically compresses them into a positive definite HODLR
matrix `B0 = L Lᵀ`. Products and solves with the factor cost `O(r n log n)`. The
off-diagonal rank `r` trades approximation quality against cost; `r = 0` gives a
block-diagonal seed.

## Installation

```bash
pip install .            # or: pip install -e ".[test,examples]"
```

Requires Python ≥ 3.9, NumPy and SciPy. The examples optionally use matplotlib
(`--plot`).

## Quick start

```python
import numpy as np
from hbfgs import hbfgs, lbfgs

# f and its gradient: f, g = fun(x)   (as with jac=True in scipy.optimize.minimize)
rng = np.random.default_rng(0)
n = 4000
z = np.sort(rng.random(n))
A = np.exp(-(z[:, None] - z[None, :])**2 / 0.01) + 1e-2 * np.eye(n)
b = rng.standard_normal(n)
fun = lambda x: (0.5 * x @ (A @ x) - b @ x, A @ x - b)

res = hbfgs(fun, np.zeros(n), memory=10, max_rank=10, leaf_size=128, disp=True)
print(res.x, res.nit, res.history["grad_norm"])

# Reference L-BFGS with the same line search and stopping rules
res2 = lbfgs(fun, np.zeros(n), memory=10)
```

When the variables have geometric or structural meaning, use it to build the tree:

```python
from hbfgs import cluster_tree, hodlr_tree

tree = cluster_tree(coords, leaf_size=128)   # recursive 2-means on variable coordinates
tree = hodlr_tree([256] * 32)                # fixed blocks, e.g. one leaf per network layer
res = hbfgs(fun, x0, tree=tree, max_rank=10)
```

The HODLR matrix class can also be used on its own:

```python
from hbfgs import HodlrCholesky

F = HodlrCholesky(tree, 2.0)              # B = 2 I
F = F.update(W, G, max_rank=10)           # HODLR approximation of B + W G Wᵀ (Algorithm 3)
y = F @ x;  x = F.solve(y)                # B x and B⁻¹ y
F.logdet(), F.rank(), F.nbytes
F = HodlrCholesky.from_matrix(A, tree, max_rank=5)   # compress a dense SPD matrix
```

## Contents

| Path | Purpose |
|---|---|
| `src/hbfgs/solvers.py` | `hbfgs` (Algorithm 4 of the paper; Hessian `H-BFGS` and inverse-Hessian `H-BFGS-i` variants) and `lbfgs` |
| `src/hbfgs/hodlr.py` | `HodlrCholesky`: positive definite HODLR matrix `B = L Lᵀ` with multiply, solve, low-rank update with compression (Algorithm 3), `from_matrix`, `logdet`, ... |
| `src/hbfgs/tree.py` | `hodlr_tree` (balanced, or over given blocks; optional permutation), `cluster_tree` (recursive 2-means) |
| `src/hbfgs/_linesearch.py` | Weak Wolfe bisection line search and the two-loop recursion |
| `examples/` | Kernel ridge regression (§6.1), logistic regression (§6.2), MLP training (§6.3) |
| `tests/` | Unit tests: `pytest` |

All public functions have NumPy-style docstrings, e.g. `help(hbfgs.hbfgs)`.

## Options

| Option | Paper | Default | Meaning |
|---|---|---|---|
| `memory` | m | 10 | pairs collected between seed updates |
| `reset_interval` | M | 200 | reset the seed to a scaled identity every M iterations (`math.inf`: never) |
| `max_rank` | r | 10 | maximum off-diagonal rank (0: block diagonal) |
| `rank_tol` | – | 0 | adaptive rank: keep σᵢ > `rank_tol`·σ₁ |
| `delta` | δ | 1e-2 | robustness: scaled off-diagonal blocks have norm ≤ 1−δ |
| `robustness` | – | `'scale'` | `'scale'` (paper) or `'clip'` the singular values |
| `variant` | – | `'hessian'` | `'hessian'` (H-BFGS) or `'inverse'` (H-BFGS-i) |
| `tree` | 𝒯 | balanced | cluster tree from `hodlr_tree` / `cluster_tree` |
| `leaf_size` | – | 128 | leaf size of the default balanced tree |
| `workers` | – | None | threads for the seed update (see [Performance](#performance)) |
| `gtol` | ε | 1e-6 | stop when ‖∇f‖∞ ≤ ε |
| `xtol` | – | 0 | stop when ‖s‖∞ ≤ `xtol`·‖x‖∞ |
| `maxiter`, `maxfev` | – | 1000, inf | |
| `c1`, `c2`, `max_ls` | – | 1e-4, 0.9, 50 | weak Wolfe bisection line search |
| `disp`, `disp_interval`, `callback` | – | False, 1, None | progress output and user callback `stop = callback(x, state)` |
| `jac`, `args` | – | None, () | separate gradient function; extra arguments for `fun` |

The result is a `scipy.optimize.OptimizeResult` with `x`, `fun`, `jac`, `status`,
`success`, `message`, `nit`, `nfev`, `grad_norm`, `time`, a `history` dict
(f, ‖∇f‖∞, step sizes, seed rank and memory per iteration), the counters
`n_seed_updates`, `n_resets`, `n_skipped_pairs`, `n_skipped_updates`, and the
final `seed` (an `HodlrCholesky`, or the float γ when the seed is γI).

`status` codes: `1` gradient tolerance, `2` step tolerance, `0` iteration or
evaluation limit, `-1` line search failure, `-2` non-finite start, `-3` stopped
by the callback.

## Algorithm

Iteration `k = 1, 2, ...` (iteration 0 is a steepest-descent step):

1. If `k % M == 0`, reset: drop the seed and all stored pairs.
2. Store the pair `(s, y)` from the previous step. It is skipped if
   `sᵀy ≤ eps·‖s‖‖y‖`, which cannot happen after a successful Wolfe step.
   While the seed is a scaled identity, use `H0 = γI` with `γ = sᵀy / yᵀy`.
3. Compute `p = −H g` with the two-loop recursion. The seed is applied as
   `B0⁻¹ q` (Hessian variant) or `H0 q` (inverse variant).
4. Run a weak Wolfe line search (bracketing and bisection).
5. Once `m` pairs are stored, compress the compact BFGS matrix
   `B0 + W G Wᵀ` (Byrd–Nocedal–Schnabel) into a new HODLR seed with
   `HodlrCholesky.update`, then drop the pairs. The first compression after a
   reset starts from `σI` with `σ = sᵀy / sᵀs`, the minimizer of ‖σs − y‖.

### Data structure

For an internal node with children `i < j`, the factor is

```
L_k = blkdiag(L_i, L_j) · [ I        0 ]      Λ = I − Q·diag(1 − √(1−σ²))·Qᵀ
                          [ Q S Uᵀ   Λ ]
```

`U` and `Q` have orthonormal columns, `S = diag(σ)` with `σ ≤ 1−δ`, and `Λ` is
the symmetric square root of the Schur complement `I − Q S² Qᵀ`. This gives
exactly the HODLR matrix of §4.2 of the paper. `Λ` and
`Λ⁻¹ = I + Q·diag(1/√(1−σ²) − 1)·Qᵀ` are each applied with two rank-r
products, so many right-hand sides are handled with BLAS-3, no compiled code is
needed, and `log det B` is available in O(n) time.

The tree is stored as flat arrays in **post-order**. The subtree of node `k` is
then the contiguous id range `first[k]..k`, and products with `L`, `Lᵀ`, `L⁻¹`,
`L⁻ᵀ` are single loops over the nodes.

### Update (Algorithm 3)

`HodlrCholesky.update` computes exactly the matrix of Algorithm 3, organized as
two sweeps over the tree. All the quantities Algorithm 3 needs at the internal
nodes (the old bases rescaled by the new factor of each child subtree, and
`L̃⁻¹W`) are stored side by side in one block `X = [W, X₀, X₁, …]`, where group
`X_d` holds the old bases of all nodes at depth `d`:

1. A **top-down** sweep applies the old factor (parents before children).
2. A **bottom-up** sweep updates each leaf's Cholesky factor, compresses each
   node (two thin QRs and an SVD of size `(r+p)×(r+p)`) as soon as its children
   are done, and applies the new factor to the ancestors' columns.

Every block of the factor is touched once per sweep, and all operations are
BLAS-3 on `p + r·depth` columns.

## Performance

Seed update and solve times (leaf size 128, `p = 20` columns, i.e. m = 10; Apple
M-series, NumPy 2.4 / SciPy 1.17 from conda-forge):

| BLAS/LAPACK |       n |  r | update, serial | update, `workers=4` | `F.solve(x)` | `F @ x` |
|---|--------:|---:|---------------:|--------------------:|-------------:|--------:|
| Accelerate |  16 384 | 10 |        0.07 s |                   – |       3.2 ms |  2.6 ms |
| Accelerate |  65 536 | 10 |        0.33 s |              0.25 s |        15 ms |   12 ms |
| Accelerate | 262 144 | 10 |        1.6 s  |              1.26 s |        66 ms |   53 ms |
| Accelerate | 262 144 | 20 |        2.6 s  |              2.02 s |        67 ms |   56 ms |
| OpenBLAS 0.3.30, 1 thread |  16 384 | 10 |  0.10 s |               – |       2.9 ms |  2.8 ms |
| OpenBLAS 0.3.30, 1 thread |  65 536 | 10 |  0.53 s |          0.34 s |        15 ms |   13 ms |
| OpenBLAS 0.3.30, 1 thread | 262 144 | 10 |  2.61 s |          1.56 s |        66 ms |   60 ms |
| OpenBLAS 0.3.30, 1 thread | 262 144 | 20 |  4.56 s |          2.44 s |        69 ms |   61 ms |

The update consists of thousands of small QR, SVD, Cholesky and matrix
products, so its speed depends mostly on how efficiently the BLAS/LAPACK library
handles small matrices. Solves and products with one vector are limited by
per-node overhead and memory bandwidth and hardly depend on the library.

* **On macOS, use Apple Accelerate.** It makes the update 1.6–1.8× faster than
  single-threaded OpenBLAS. With conda-forge:
  `conda install -c conda-forge "libblas=*=*_newaccelerate"`. Check which library
  NumPy and SciPy use with `numpy.show_config()` and `scipy.show_config()`
  (NumPy's PyPI wheels for macOS ≥ 14 use Accelerate). Accelerate needs no
  thread settings: limiting it to one thread (`VECLIB_MAXIMUM_THREADS=1`) made
  no measurable difference.
* **With OpenBLAS, limit BLAS threads** for the update, e.g.
  `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1`, or locally with
  [`threadpoolctl`](https://github.com/joblib/threadpoolctl):
  `with threadpool_limits(1): res = hbfgs(...)`. With OpenBLAS' default
  threading the serial update took 0.97 s instead of 0.53 s at n = 65 536. (If
  your objective function benefits from a threaded BLAS, it may still be faster
  overall to keep it.)
* **Use `workers=k` for large problems.** Independent subtrees are then updated
  concurrently by a thread pool; NumPy and SciPy release the GIL inside BLAS and
  LAPACK. The result is identical to the serial update. The gain is larger the
  slower the individual LAPACK calls are: 1.5–1.9× with OpenBLAS, 1.2–1.3× with
  Accelerate (best at about 4 threads in both cases).
* Larger leaves (fewer nodes) reduce the per-node overhead.

## Testing

```bash
pip install -e ".[test]"
pytest
```

The tests check, among other things, that the update is exact when the rank is
unbounded, that Algorithm 3 produces the same matrix as compressing
`B + W G Wᵀ` directly (§4.2) for all robustness modes, the factor identities
(`L Lᵀ = B`, solves, log-determinant), permutations, the spectrum bound from the
robustness step, and the solvers on quadratic and Rosenbrock problems.
