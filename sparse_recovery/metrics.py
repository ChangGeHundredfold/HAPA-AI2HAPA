from __future__ import annotations

"""Method-independent endpoint metrics for sparse recovery."""

from dataclasses import asdict, dataclass
import math

import numpy as np

from .common import SparseRecoveryInstance, matvec, rmatvec, soft_threshold
from .model import denominator_g, numerator_phi


@dataclass(frozen=True)
class ProximalResidualResult:
    value: float
    tau: float
    theta: float
    evaluation_method: str
    mandatory_active_coordinates: int
    tied_active_candidates: int
    selected_tied_coordinates: int
    active_tie_magnitude: float
    active_branch_count_exact: str
    active_branch_count_log10: float

    def as_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def _prox_l1_box(value: np.ndarray, threshold: float, vartheta: float) -> np.ndarray:
    prox = soft_threshold(np.asarray(value, dtype=float), float(threshold))
    if np.isfinite(vartheta):
        prox = np.clip(prox, -float(vartheta), float(vartheta))
    return prox


def active_index_proximal_residual(
    instance: SparseRecoveryInstance,
    x: np.ndarray,
    tau: float,
    *,
    denom_tol: float = 1e-14,
) -> ProximalResidualResult:
    r"""Compute the manuscript residual ``R_tau(x)`` exactly in O(n log n).

    The finite-max representation has exponentially many exact active
    branches when the top-k threshold is tied. The indexwise proximal map is
    coordinate separable, so maximizing its squared norm reduces to selecting
    the required number of tied coordinates with largest residual gains. For
    a selected zero coordinate, the better of its two active signs is used.
    This is exactly equivalent to exhaustive active-branch enumeration.
    """

    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size != instance.n:
        raise ValueError(f"x has length {x.size}, expected {instance.n}")
    tau = float(tau)
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError("tau must be finite and positive")

    denominator = denominator_g(x, instance.gamma, instance.k)
    if denominator <= float(denom_tol):
        raise ValueError(
            f"Cannot evaluate proximal residual: denominator {denominator:.3e} "
            f"is <= denom_tol={float(denom_tol):.3e}"
        )
    theta = numerator_phi(x, instance.G, instance.y, instance.gamma) / denominator
    residual = matvec(instance.G, x) - instance.y
    grad = rmatvec(instance.G, residual)

    base_argument = x - grad / tau
    branch_shift = float(theta) * float(instance.gamma) / tau
    prox_unselected = _prox_l1_box(base_argument, instance.gamma / tau, instance.vartheta)
    prox_plus = _prox_l1_box(base_argument + branch_shift, instance.gamma / tau, instance.vartheta)
    prox_minus = _prox_l1_box(base_argument - branch_shift, instance.gamma / tau, instance.vartheta)

    unselected_sq = (tau * (x - prox_unselected)) ** 2
    plus_sq = (tau * (x - prox_plus)) ** 2
    minus_sq = (tau * (x - prox_minus)) ** 2
    selected_sq = np.where(x > 0.0, plus_sq, np.where(x < 0.0, minus_sq, np.maximum(plus_sq, minus_sq)))
    gains = selected_sq - unselected_sq

    k_eff = max(0, min(int(instance.k), int(instance.n)))
    if k_eff == 0:
        max_squared = float(np.sum(unselected_sq))
        active_count = 1
        mandatory_count = tie_count = selected_ties = 0
        tie_magnitude = 0.0
    else:
        abs_x = np.abs(x)
        order = np.lexsort((np.arange(instance.n), -abs_x))
        tie_magnitude = float(abs_x[order[k_eff - 1]])
        mandatory_mask = abs_x > tie_magnitude
        tie_mask = abs_x == tie_magnitude
        mandatory_count = int(np.count_nonzero(mandatory_mask))
        tie_indices = np.flatnonzero(tie_mask)
        tie_count = int(tie_indices.size)
        selected_ties = int(k_eff - mandatory_count)
        if selected_ties < 0 or selected_ties > tie_count:
            raise RuntimeError("Invalid exact top-k active-face partition")

        max_squared = float(np.sum(unselected_sq) + np.sum(gains[mandatory_mask]))
        if selected_ties:
            # The index secondary key makes the maximizing representative
            # deterministic without changing the maximum value.
            tie_order = np.lexsort((tie_indices, -gains[tie_indices]))
            chosen = tie_indices[tie_order[:selected_ties]]
            max_squared += float(np.sum(gains[chosen]))

        active_count = math.comb(tie_count, selected_ties)
        if tie_magnitude == 0.0:
            active_count *= 2**selected_ties

    # Roundoff in a sum of signed gains can produce a tiny negative value.
    max_squared = max(0.0, float(max_squared))
    return ProximalResidualResult(
        value=float(np.sqrt(max_squared)),
        tau=tau,
        theta=float(theta),
        evaluation_method="exact_compact_topk_active_face",
        mandatory_active_coordinates=mandatory_count,
        tied_active_candidates=tie_count,
        selected_tied_coordinates=selected_ties,
        active_tie_magnitude=tie_magnitude,
        active_branch_count_exact=str(active_count),
        active_branch_count_log10=float(math.log10(active_count)) if active_count > 0 else float("-inf"),
    )
