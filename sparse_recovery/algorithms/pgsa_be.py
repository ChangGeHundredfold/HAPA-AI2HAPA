"""PGSA with backtracked extrapolation for sparse recovery.

This is the specialization of Algorithm 1 in Li, Shen, Zhang, and Zhou
(ACHA, 2022) to

    (0.5 ||Gx-y||^2 + gamma ||x||_1)
    / (gamma ||x||_{(k,1)})

over the box ``[-vartheta, vartheta]^n``.  The denominator subgradient is
always evaluated at the current iterate, as required by PGSA_BE.  Only the
forward gradient is evaluated at the extrapolated point.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from sparse_recovery.common import AlgoResult, AlgorithmParams, SparseRecoveryInstance
from sparse_recovery.model import DenominatorZeroError, denominator_g, grad_f, subgradient_topk_abs

from ._base import (
    RelativeDecreaseWindow,
    append_history,
    check_stop_running,
    effective_deadline,
    failed_result,
    finalize_result,
    initial_x,
    prox_l1_box,
)
from sparse_recovery.common import spectral_norm_squared


def _raw_params(params: dict[str, Any] | AlgorithmParams | None) -> dict[str, Any]:
    return dict(params) if isinstance(params, dict) else {}


def _resolve_alpha(specification: Any, lipschitz: float) -> tuple[float, str]:
    if specification is None or (
        isinstance(specification, str)
        and specification.strip().lower().replace("_", "") in {"1/lf", "inverse_lf", "inverself"}
    ):
        return 1.0 / lipschitz, "1/L_f"
    if isinstance(specification, str):
        raise ValueError("PGSA_BE alpha must be positive or '1/L_f'.")
    alpha = float(specification)
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("PGSA_BE alpha must be finite and positive.")
    if alpha > 1.0 / lipschitz * (1.0 + 1e-12):
        raise ValueError("PGSA_BE requires alpha <= 1/L_f for this convex smooth term.")
    return alpha, "explicit"


def run_algorithm(
    instance: SparseRecoveryInstance,
    params: dict[str, Any] | AlgorithmParams | None = None,
    x0: np.ndarray | None = None,
    seed: int = 0,
) -> AlgoResult:
    """Run PGSA_BE with a constant extrapolation parameter."""

    p = params if isinstance(params, AlgorithmParams) else AlgorithmParams.from_mapping(params)
    raw = _raw_params(params)
    lipschitz = max(float(spectral_norm_squared(instance.G)), 1e-12)
    alpha, alpha_source = _resolve_alpha(raw.get("alpha", 0.5), lipschitz)
    beta = float(raw.get("beta_pg", 0.5))
    eps_pg = float(raw.get("eps_pg", 1e-3))
    if not np.isfinite(beta) or not 0.0 <= beta < 1.0:
        raise ValueError("PGSA_BE beta_pg must lie in [0, 1).")
    # The least-squares term is convex, hence l=0 in Algorithm 1.
    if not np.isfinite(eps_pg) or not 0.0 < eps_pg < 1.0 - beta * beta:
        raise ValueError("PGSA_BE requires 0 < eps_pg < 1-beta_pg^2.")
    backtrack_threshold = beta * beta / (1.0 - eps_pg)

    x = initial_x(instance, x0, seed)
    x_previous = x.copy()
    rows: list[dict[str, Any]] = []
    rel_window = RelativeDecreaseWindow(p.window_v)
    algorithm = "pgsa_be"
    start = time.perf_counter()
    deadline = effective_deadline(start, p)
    try:
        previous_objective, _, previous_denominator = append_history(
            rows,
            0,
            start,
            instance,
            x,
            np.nan,
            0.0,
            "initial",
            p.denom_tol,
            lipschitz=lipschitz,
            alpha=alpha,
            beta_pg=beta,
            eps_pg=eps_pg,
            backtracked=False,
        )
    except DenominatorZeroError as exc:
        return failed_result(instance, x, rows, start, algorithm, "denominator_zero", str(exc))

    stop_reason = "max_iter"
    backtrack_count = 0
    for iteration in range(1, p.max_iter + 1):
        if time.perf_counter() >= deadline:
            stop_reason = "time_limit"
            break
        old = x.copy()
        denominator_subgradient = instance.gamma * subgradient_topk_abs(old, instance.k)
        extrapolated = old + beta * (old - x_previous)
        candidate = prox_l1_box(
            extrapolated
            - alpha * grad_f(extrapolated, instance.G, instance.y)
            + alpha * previous_objective * denominator_subgradient,
            alpha * instance.gamma,
            instance.vartheta,
        )
        candidate_denominator = denominator_g(candidate, instance.gamma, instance.k)
        denominator_ratio = candidate_denominator / previous_denominator
        backtracked = bool(
            not np.isfinite(candidate_denominator) or candidate_denominator <= p.denom_tol
            or denominator_ratio < backtrack_threshold
        )
        if backtracked:
            if time.perf_counter() >= deadline:
                stop_reason = "time_limit"
                break
            backtrack_count += 1
            candidate = prox_l1_box(
                old
                - alpha * grad_f(old, instance.G, instance.y)
                + alpha * previous_objective * denominator_subgradient,
                alpha * instance.gamma,
                instance.vartheta,
            )

        if time.perf_counter() >= deadline:
            stop_reason = "time_limit"
            break
        step_norm = float(np.linalg.norm(candidate - old))
        try:
            new_objective, _, new_denominator = append_history(
                rows,
                iteration,
                start,
                instance,
                candidate,
                0.0,
                step_norm,
                "backtracked_nonextrapolated" if backtracked else "extrapolated",
                p.denom_tol,
                lipschitz=lipschitz,
                alpha=alpha,
                beta_pg=beta,
                eps_pg=eps_pg,
                denominator_ratio=float(denominator_ratio),
                backtrack_threshold=float(backtrack_threshold),
                backtracked=backtracked,
            )
        except DenominatorZeroError as exc:
            return failed_result(instance, old, rows, start, algorithm, "denominator_zero", str(exc))
        if time.perf_counter() >= deadline:
            rows.pop()
            stop_reason = "time_limit"
            break

        relative_decrease = (previous_objective - new_objective) / max(1.0, previous_objective)
        rows[-1]["rel_decrease"] = float(relative_decrease)
        rel_window.append(float(relative_decrease))
        x_previous = old
        x = candidate
        previous_objective = new_objective
        previous_denominator = new_denominator
        maybe_stop = check_stop_running(iteration, start, rel_window, p)
        if maybe_stop:
            stop_reason = maybe_stop
            break

    return finalize_result(
        instance,
        x,
        rows,
        start,
        algorithm,
        stop_reason,
        {
            "lipschitz": lipschitz,
            "alpha": alpha,
            "alpha_source": alpha_source,
            "beta_pg": beta,
            "eps_pg": eps_pg,
            "backtrack_count": backtrack_count,
        },
    )
