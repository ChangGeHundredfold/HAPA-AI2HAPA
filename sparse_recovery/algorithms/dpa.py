from __future__ import annotations

import time
from typing import Any

import numpy as np

from sparse_recovery.common import (
    AlgoResult,
    AlgorithmParams,
    SparseRecoveryInstance,
    matvec,
    rmatvec,
    spectral_norm_squared,
)
from sparse_recovery.model import DenominatorZeroError, subgradient_topk_abs

from ._base import (
    append_history,
    RelativeDecreaseWindow,
    check_stop_running,
    effective_deadline,
    failed_result,
    finalize_result,
    initial_x,
    prox_l1_box,
)


def _smooth_value_grad(instance: SparseRecoveryInstance, x: np.ndarray, linear_term: np.ndarray) -> tuple[float, np.ndarray]:
    residual = matvec(instance.G, x) - instance.y
    value = 0.5 * float(residual @ residual) + float(linear_term @ x)
    grad = rmatvec(instance.G, residual) + linear_term
    return value, grad


def _apg_parametric_step(
    instance: SparseRecoveryInstance,
    x: np.ndarray,
    linear_term: np.ndarray,
    inner_iter: int,
    L0: float,
    *,
    deadline: float = float("inf"),
) -> np.ndarray:
    L = max(float(L0), 1e-12)
    s = x.copy()
    current = x.copy()
    previous_step = np.zeros_like(x)
    alpha = 1.0
    best = x.copy()
    best_value, _ = _smooth_value_grad(instance, x, linear_term)
    best_value += instance.gamma * float(np.linalg.norm(x, 1))

    for _ in range(inner_iter):
        if time.perf_counter() >= deadline:
            raise TimeoutError("Budget exhausted during the DPA inner solve")
        old_current = current.copy()
        f_old, g_old = _smooth_value_grad(instance, s, linear_term)
        for _bt in range(10000):
            if time.perf_counter() >= deadline:
                raise TimeoutError("Budget exhausted during DPA backtracking")
            proposal = prox_l1_box(s - g_old / L, instance.gamma / L, instance.vartheta)
            diff = proposal - s
            r_sum = float(diff @ diff)
            residual = matvec(instance.G, proposal) - instance.y
            f_new = 0.5 * float(residual @ residual) + float(linear_term @ proposal)
            l_sum = f_new - f_old - float(g_old @ diff)
            if np.isfinite(f_new) and (r_sum <= 1e-100 or l_sum <= 0.5 * r_sum * L):
                break
            L *= 2.0
            if not np.isfinite(L):
                raise ArithmeticError("DPA backtracking curvature overflowed")
        else:
            raise ArithmeticError("DPA exhausted its 10000 backtracking trials")
        current = proposal
        curr_value = f_new + instance.gamma * float(np.linalg.norm(current, 1))
        if curr_value < best_value:
            best_value = curr_value
            best = current.copy()
        alpha_prev = alpha
        alpha = (1.0 + np.sqrt(4.0 * alpha * alpha + 1.0)) / 2.0
        beta = (alpha_prev - 1.0) / alpha
        s = current + beta * previous_step
        previous_step = current - old_current
    if time.perf_counter() >= deadline:
        raise TimeoutError("Budget exhausted before completing the DPA inner solve")
    return best


def _resolve_inner_l0(instance: SparseRecoveryInstance, params: AlgorithmParams) -> tuple[float, str]:
    specification = params.lipschitz
    if specification is None or (
        isinstance(specification, str) and specification.strip().lower() in {"l_f", "lf", "auto"}
    ):
        value = spectral_norm_squared(instance.G)
        source = "L_f=||G||_2^2"
    else:
        if isinstance(specification, str):
            raise ValueError(
                "DPA lipschitz must be a positive number, null, or 'L_f'; "
                f"received {specification!r}"
            )
        value = float(specification)
        source = "explicit"
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"DPA requires a finite positive inner L0; received {value!r}")
    return max(float(value), 1e-12), source


def run_algorithm(
    instance: SparseRecoveryInstance,
    params: dict[str, Any] | AlgorithmParams | None = None,
    x0: np.ndarray | None = None,
    seed: int = 0,
) -> AlgoResult:
    p = params if isinstance(params, AlgorithmParams) else AlgorithmParams.from_mapping(params)
    inner_l0, inner_l0_source = _resolve_inner_l0(instance, p)
    x = initial_x(instance, x0, seed)
    rows: list[dict[str, Any]] = []
    rel_window = RelativeDecreaseWindow(p.window_v)

    algorithm = "dpa"
    start = time.perf_counter()
    deadline = effective_deadline(start, p)
    try:
        prev_obj, _, _ = append_history(
            rows,
            0,
            start,
            instance,
            x,
            np.nan,
            0.0,
            "initial",
            p.denom_tol,
            inner_iter=p.inner_iter,
            inner_l0=inner_l0,
            inner_l0_source=inner_l0_source,
        )
    except DenominatorZeroError as exc:
        return failed_result(instance, x, rows, start, algorithm, "denominator_zero", str(exc))

    stop_reason = "max_iter"

    for iteration in range(1, p.max_iter + 1):
        if time.perf_counter() >= deadline:
            stop_reason = "time_limit"
            break
        old = x.copy()
        subgrad_g = instance.gamma * subgradient_topk_abs(x, instance.k)
        linear_term = -prev_obj * subgrad_g
        try:
            candidate = _apg_parametric_step(
                instance, old, linear_term, p.inner_iter, L0=inner_l0, deadline=deadline,
            )
        except TimeoutError:
            stop_reason = "time_limit"
            break
        except ArithmeticError as exc:
            return failed_result(instance, old, rows, start, algorithm, "line_search_failed", str(exc))
        step_norm = float(np.linalg.norm(candidate - old))
        try:
            new_obj, _, _ = append_history(
                rows,
                iteration,
                start,
                instance,
                candidate,
                0.0,
                step_norm,
                "updated",
                p.denom_tol,
                lambda_t=prev_obj,
                inner_iter=p.inner_iter,
                inner_l0=inner_l0,
                inner_l0_source=inner_l0_source,
            )
        except DenominatorZeroError as exc:
            return failed_result(instance, old, rows, start, algorithm, "denominator_zero", str(exc))
        if time.perf_counter() >= deadline:
            rows.pop()
            stop_reason = "time_limit"
            break
        x = candidate
        rel = (prev_obj - new_obj) / max(1.0, prev_obj)
        rows[-1]["rel_decrease"] = float(rel)
        rel_window.append(float(rel))
        prev_obj = new_obj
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
            "inner_iter": p.inner_iter,
            "inner_l0": inner_l0,
            "inner_l0_source": inner_l0_source,
        },
    )
