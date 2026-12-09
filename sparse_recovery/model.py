from __future__ import annotations

import numpy as np
from scipy import sparse

from .common import MatrixLike, matvec, rmatvec


class DenominatorZeroError(ValueError):
    """Raised when the fractional objective denominator is numerically zero."""


def _flat(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(-1)


def topk_abs_sum(x: np.ndarray, k: int) -> float:
    x = _flat(x)
    n = x.size
    k = int(k)
    if k <= 0 or n == 0:
        return 0.0
    if k >= n:
        return float(np.sum(np.abs(x)))
    active = _topk_indices(x, k)
    return float(np.sum(np.abs(x[active])))


def _topk_indices(x: np.ndarray, k: int) -> np.ndarray:
    x = _flat(x)
    n = x.size
    if k <= 0 or n == 0:
        return np.array([], dtype=int)
    if k >= n:
        return np.arange(n, dtype=int)
    abs_x = np.abs(x)
    if not np.all(np.isfinite(abs_x)):
        # Keep the historical ordering for invalid diagnostic inputs. Valid
        # algorithm iterates are finite, so they use the linear-time cutoff
        # selection below.
        order = np.lexsort((np.arange(n), -abs_x))
        return np.asarray(order[:k], dtype=int)

    # Find the k-th largest magnitude in expected O(n), then resolve the
    # cutoff plateau by increasing coordinate index. Only the selected k
    # coordinates are sorted, preserving the documented ordering
    # (-abs(x_i), i) without sorting all n coordinates.
    cutoff = float(np.partition(abs_x, n - k)[n - k])
    above = np.flatnonzero(abs_x > cutoff)
    needed = int(k - above.size)
    tied = np.flatnonzero(abs_x == cutoff)[:needed]
    active = np.concatenate((above, tied))
    order = np.lexsort((active, -abs_x[active]))
    return np.asarray(active[order], dtype=int)


def denominator_g(x: np.ndarray, gamma: float, k: int) -> float:
    return float(gamma) * topk_abs_sum(x, k)


def numerator_phi(x: np.ndarray, G: MatrixLike, y: np.ndarray, gamma: float) -> float:
    x = _flat(x)
    y = _flat(y)
    residual = matvec(G, x) - y
    return 0.5 * float(residual @ residual) + float(gamma) * float(np.linalg.norm(x, 1))


def objective_F(
    x: np.ndarray,
    G: MatrixLike,
    y: np.ndarray,
    gamma: float,
    k: int,
    denom_tol: float = 1e-14,
) -> float:
    denom = denominator_g(x, gamma, k)
    if denom <= denom_tol:
        raise DenominatorZeroError(
            f"denominator gamma*topk_abs_sum(x,k)={denom:.3e} is <= denom_tol={denom_tol:.3e}"
        )
    return numerator_phi(x, G, y, gamma) / denom


def grad_f(x: np.ndarray, G: MatrixLike, y: np.ndarray) -> np.ndarray:
    x = _flat(x)
    y = _flat(y)
    return rmatvec(G, matvec(G, x) - y)


def coordinate_lipschitz(G: MatrixLike) -> np.ndarray:
    if sparse.issparse(G):
        return np.asarray(G.power(2).sum(axis=0), dtype=float).reshape(-1)
    arr = np.asarray(G, dtype=float)
    return np.sum(arr * arr, axis=0).reshape(-1)


def project_box(x: np.ndarray, vartheta: float) -> np.ndarray:
    x = _flat(x)
    if np.isinf(vartheta):
        return x.copy()
    return np.clip(x, -float(vartheta), float(vartheta))


def feasibility_box_violation(x: np.ndarray, vartheta: float) -> float:
    x = _flat(x)
    if np.isinf(vartheta):
        return 0.0
    return float(np.maximum(np.abs(x) - float(vartheta), 0.0).max(initial=0.0))


def subgradient_topk_abs(x: np.ndarray, k: int, tie_policy: str = "deterministic") -> np.ndarray:
    if tie_policy != "deterministic":
        raise ValueError("Only deterministic tie_policy is supported")
    x = _flat(x)
    subgrad = np.zeros_like(x)
    active = _topk_indices(x, k)
    signs = np.sign(x[active])
    signs[signs == 0.0] = 1.0
    subgrad[active] = signs
    return subgrad


def topk_active_indices(x: np.ndarray, k: int) -> np.ndarray:
    return _topk_indices(x, k)
