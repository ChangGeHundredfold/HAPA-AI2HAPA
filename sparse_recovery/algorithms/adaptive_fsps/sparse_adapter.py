"""Sparse-recovery model for the shared literal Adaptive FSPS-NLS engine.

The Tao splitting is A=K=I, g(v)=lambda*||v||_1 and
h(x)=||Gx-y||^2/2.  In particular, no auxiliary quadratic splitting
coefficient is added to the sparse numerator.  Model evaluation caches reuse
only values at exactly equal arrays and do not change any iterate.
"""
from __future__ import annotations

import time
from dataclasses import asdict, is_dataclass

import numpy as np


SPARSE_DEFAULTS = {
    "max_iter": 2**63 - 1,
    "time_limit": 100.0,
    "step_tol": 0.0,
    "stop_rule": "objective_window",
    "window_q": 500,
    "window_tol": 1e-12,
    "window_measure": "relative",
}


def _spectral_norm_squared(matrix):
    # This path is for standalone use only. Formal runs pass the saved L_f.
    try:
        from scipy import sparse
        from scipy.sparse.linalg import svds
    except ImportError:
        sparse = None
    if sparse is not None and sparse.issparse(matrix):
        if min(matrix.shape) <= 1:
            return float(matrix.multiply(matrix).sum())
        v0 = np.random.default_rng(0).normal(size=min(matrix.shape))
        singular = svds(matrix, k=1, return_singular_vectors=False, v0=v0)
        return float(singular[0] ** 2)
    return float(np.linalg.norm(np.asarray(matrix), ord=2) ** 2)


class SparseModel:
    """Exact sparse objective and the model callbacks required by engine.run."""

    def __init__(self, instance, x0, known_lipschitz=None):
        self.G = instance.G
        self.y = np.asarray(instance.y, dtype=float).reshape(-1)
        self.x0 = np.asarray(x0, dtype=float).reshape(-1).copy()
        self.lam = float(instance.gamma)
        self.k = int(instance.k)
        self.vartheta = float(instance.vartheta)
        self.n = self.x0.size
        if self.G.shape != (self.y.size, self.n):
            raise ValueError("The sparse matrix, observations and x0 have incompatible shapes")
        if (not np.all(np.isfinite(self.x0)) or not np.all(np.isfinite(self.y))
                or self.lam <= 0 or self.vartheta <= 0
                or self.k <= 0 or self.k > self.n):
            raise ValueError("Invalid sparse model parameters or initialization")
        if np.max(np.abs(self.x0), initial=0.0) > self.vartheta:
            raise ValueError("The shared sparse x0 must belong to the box")
        self.L_h = float(known_lipschitz) if known_lipschitz is not None else _spectral_norm_squared(self.G)
        if not np.isfinite(self.L_h) or self.L_h <= 0:
            raise ValueError("L_f must be finite and positive")
        self.sigma_A_squared = 1.0
        self._x = None
        self._residual = None
        self._h = None
        self._gradient = None
        self._indices = None
        self._denominator = None
        self._counts = {
            "matrix_products_G": 0,
            "matrix_products_GT": 0,
            "state_evaluations": 0,
            "objective_evaluations": 0,
            "denominator_evaluations": 0,
            "denominator_subgradient_evaluations": 0,
            "projection_evaluations": 0,
        }

    def _point(self, x):
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape != self.x0.shape or not np.all(np.isfinite(x)):
            raise ValueError("Invalid sparse evaluation point")
        if self._x is None or not np.array_equal(self._x, x):
            self._x = x.copy()
            self._residual = None
            self._h = None
            self._gradient = None
            self._indices = None
            self._denominator = None
        return x

    def _smooth_value(self, x):
        self._point(x)
        if self._residual is None:
            self._residual = np.asarray(self.G @ self._x, dtype=float).reshape(-1) - self.y
            self._counts["matrix_products_G"] += 1
            self._h = 0.5 * float(self._residual @ self._residual)
        return self._h

    def _topk_indices(self, x):
        self._point(x)
        if self._indices is None:
            absolute = np.abs(self._x)
            if self.k == self.n:
                active = np.arange(self.n)
            else:
                cutoff = np.partition(absolute, self.n - self.k)[self.n - self.k]
                above = np.flatnonzero(absolute > cutoff)
                tied = np.flatnonzero(absolute == cutoff)[:self.k - above.size]
                active = np.concatenate((above, tied))
            self._indices = active[np.lexsort((active, -absolute[active]))]
        return self._indices

    def objective(self, x):
        self._counts["objective_evaluations"] += 1
        smooth = self._smooth_value(x)
        numerator = smooth + self.lam * float(np.abs(self._x).sum())
        denominator = self.denominator(self._x)
        return numerator / denominator if denominator > 0 else float("inf")

    def state(self, x, gamma):
        """Return z=prox_(g*/gamma)(x/gamma), g_gamma(x)+h(x)."""
        self._counts["state_evaluations"] += 1
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("The smoothing parameter must be finite and positive")
        smooth = self._smooth_value(x)
        z = np.clip(self._x / gamma, -self.lam, self.lam)
        psi_base = smooth + float(self._x @ z) - 0.5 * gamma * float(z @ z)
        return z, psi_base

    def smooth_grad(self, x):
        self._smooth_value(x)
        if self._gradient is None:
            self._gradient = np.asarray(self.G.T @ self._residual, dtype=float).reshape(-1)
            self._counts["matrix_products_GT"] += 1
        return self._gradient.copy()

    def denominator(self, x):
        self._counts["denominator_evaluations"] += 1
        active = self._topk_indices(x)
        if self._denominator is None:
            self._denominator = self.lam * float(np.abs(self._x[active]).sum())
        return self._denominator

    def denominator_subgrad(self, x):
        self._counts["denominator_subgradient_evaluations"] += 1
        active = self._topk_indices(x)
        result = np.zeros(self.n)
        # At a zero component either sign is a valid active norm branch.
        signs = np.sign(self._x[active])
        signs[signs == 0] = 1.0
        result[active] = self.lam * signs
        return result

    def projection(self, v):
        self._counts["projection_evaluations"] += 1
        return np.clip(v, -self.vartheta, self.vartheta)

    def adjoint(self, z):
        return np.asarray(z, dtype=float).copy()

    def stats(self):
        return dict(self._counts)


def run_adaptive_sparse(instance, x0, config=None, *, known_lipschitz=None):
    """Run the common engine from the saved shared sparse initialization.

    Method-specific model construction belongs to the timed interval. The
    saved common L_f can be supplied by the campaign loader. Endpoint metrics
    and strict-active residual evaluation must be performed after this returns.
    """
    started = time.perf_counter()
    try:
        from .engine import run
    except ImportError:
        from engine import run
    settings = dict(SPARSE_DEFAULTS)
    if config is not None:
        settings.update(asdict(config) if is_dataclass(config) else dict(config))
    model = SparseModel(instance, x0, known_lipschitz=known_lipschitz)
    result = run(model, settings, start_time=started)
    result["model_parameters"] = {
        "decomposition": "A=K=I; g=lambda*l1; h=squared_loss/2",
        "lambda": model.lam,
        "k": model.k,
        "vartheta": model.vartheta,
        "L_f": model.L_h,
        "sigma_A_squared": model.sigma_A_squared,
    }
    return result
