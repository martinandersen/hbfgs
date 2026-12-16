"""First-order oracle for training a deep MLP on a teacher-student task.

This is the test problem of Section 6.3 of the paper.

Architecture
    * ``L = 2**k`` hidden layers, each with 16 x 16 weights (256 parameters)
      and no biases, so ``p = 256 * L`` parameters,
    * smooth activation ('tanh' (default), 'softplus' or 'elu'),
    * fixed (not trainable) linear readout ``c`` to a scalar output.

Data
    Synthetic teacher-student regression in R^16 with small Gaussian noise.

The parameters of layer ``l`` are ``theta[256*l : 256*(l+1)]`` (the 16 x 16
weight matrix in row-major order), so ``hodlr_tree([256] * L)`` gives one
HODLR leaf per layer.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class MLPProblem:
    L: int                 # number of layers
    width: int             # 16
    p: int                 # number of parameters
    X: np.ndarray          # inputs (width x N)
    y: np.ndarray          # targets (N,)
    c: np.ndarray          # readout (width,)
    theta0: np.ndarray     # initial parameters (p,)
    activation: str = "tanh"
    beta: float = 1.0      # softplus steepness
    alpha: float = 1.0     # ELU parameter

    # -- activation and derivative -------------------------------------
    def phi(self, Z):
        if self.activation == "tanh":
            return np.tanh(Z)
        if self.activation == "softplus":
            bZ = self.beta * Z
            return (np.maximum(bZ, 0) + np.log1p(np.exp(-np.abs(bZ)))) / self.beta
        if self.activation == "elu":
            return np.where(Z > 0, Z, self.alpha * np.expm1(np.minimum(Z, 0)))
        raise ValueError(f"unknown activation {self.activation!r}")

    def dphi(self, Z, A):
        if self.activation == "tanh":
            return 1 - A ** 2
        if self.activation == "softplus":
            return 0.5 * (1 + np.tanh(0.5 * self.beta * Z))
        if self.activation == "elu":
            return np.where(Z > 0, 1.0, self.alpha * np.exp(np.minimum(Z, 0)))
        raise ValueError(f"unknown activation {self.activation!r}")

    # -- parameters ----------------------------------------------------
    def unpack(self, theta):
        """Layer weights as an (L, width, width) view of theta."""
        return np.asarray(theta).reshape(self.L, self.width, self.width)

    def forward(self, theta, X=None):
        """Predictions for parameters theta and inputs X (default: training data)."""
        A = self.X if X is None else X
        for Wl in self.unpack(theta):
            A = self.phi(Wl @ A)
        return self.c @ A

    def eval(self, theta):
        """Mean squared error f and its gradient g."""
        W = self.unpack(theta)
        As, Zs = [self.X], []
        for Wl in W:
            Zs.append(Wl @ As[-1])
            As.append(self.phi(Zs[-1]))
        r = self.c @ As[-1] - self.y
        N = self.X.shape[1]
        f = float(np.mean(r ** 2))
        # Backpropagation; dL/dA_L = c (2/N r)^T
        g = np.empty((self.L, self.width, self.width))
        Delta = np.outer(self.c, (2.0 / N) * r) * self.dphi(Zs[-1], As[-1])
        g[-1] = Delta @ As[-2].T
        for l in range(self.L - 2, -1, -1):
            Delta = (W[l + 1].T @ Delta) * self.dphi(Zs[l], As[l + 1])
            g[l] = Delta @ As[l].T
        return f, g.ravel()


def mlp_problem(k, N, seed=42, activation="tanh", noise_std=0.01,
                beta=1.0, alpha=1.0):
    """Create an :class:`MLPProblem` with ``2**k`` layers and ``N`` samples."""
    rng = np.random.default_rng(seed)
    L, w = 2 ** k, 16
    X = rng.standard_normal((w, N))
    c = np.ones(w) / np.sqrt(w)
    prob = MLPProblem(L=L, width=w, p=L * w * w, X=X, y=np.zeros(N), c=c,
                      theta0=np.zeros(L * w * w), activation=activation.lower(),
                      beta=beta, alpha=alpha)
    # Teacher weights for the targets, then the initialization.
    Wtrue = rng.standard_normal((L, w, w)) / np.sqrt(w)
    y = prob.forward(Wtrue.ravel())
    if noise_std > 0:
        y = y + noise_std * rng.standard_normal(N)
    prob.y = y
    prob.theta0 = (rng.standard_normal((L, w, w)) / np.sqrt(w)).ravel()
    return prob
