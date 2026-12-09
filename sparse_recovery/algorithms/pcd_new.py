"""Behavior-preserving, sparse-column optimized PCD implementation.

``pcd_new`` solves the same exact coordinate subproblem as ``pcd_strict`` and
keeps its cyclic rule and stopping test.  It changes only the execution path:
the matrix is converted to CSC once, residual and objective components are
updated incrementally, and the top-k state computed by the subproblem is reused
when recording the accepted iterate.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import sparse

from sparse_recovery.common import AlgoResult, AlgorithmParams, SparseRecoveryInstance, matvec
from sparse_recovery.model import DenominatorZeroError, coordinate_lipschitz, topk_abs_sum

from ._base import (
    RelativeDecreaseWindow,
    check_stop_running,
    effective_deadline,
    failed_result,
    finalize_result,
    initial_x,
)
from .pcd import _coordinate_bounds, solve_pcd_subproblem


DEFAULT_MAX_COORDINATE_UPDATES = 1_000_000


def _topk_other_state_from_abs(
    abs_x: np.ndarray,
    coordinate: int,
    k: int,
    workspace: np.ndarray,
) -> tuple[float, float, float | None]:
    """Return top-k and top-(k-1) sums of ``abs(x_{-i})`` with one partition."""

    n = int(abs_x.size)
    k = int(k)
    if n <= 1 or k <= 0:
        return 0.0, 0.0, None
    if k >= n:
        total = float(np.sum(abs_x) - abs_x[coordinate])
        return total, total, None

    workspace[:] = abs_x
    workspace[coordinate] = -np.inf
    pivot = n - k
    workspace.partition(pivot)
    largest = workspace[pivot:]
    top_k = float(np.sum(largest))
    threshold = float(np.min(largest))
    return top_k, float(top_k - threshold), threshold


def _cached_history_row(
    rows: list[dict[str, Any]],
    iteration: int,
    start_time: float,
    least_squares: float,
    l1_norm: float,
    topk_sum: float,
    gamma: float,
    denom_tol: float,
    rel_decrease: float,
    step_norm: float,
    status_detail: str,
    **extra: Any,
) -> float:
    numerator = float(least_squares + gamma * l1_norm)
    denominator = float(gamma * topk_sum)
    if denominator <= denom_tol:
        raise DenominatorZeroError(
            f"denominator gamma*topk_abs_sum(x,k)={denominator:.3e} "
            f"is <= denom_tol={denom_tol:.3e}"
        )
    objective = float(numerator / denominator)
    row = {
        "iter": int(iteration),
        "time_sec": float(time.perf_counter() - start_time),
        "objective": objective,
        "numerator": numerator,
        "denominator": denominator,
        "rel_decrease": float(rel_decrease),
        "step_norm": float(step_norm),
        "status_detail": status_detail,
        "window_eligible": bool(iteration > 0),
    }
    row.update(extra)
    rows.append(row)
    return objective


def run_algorithm(
    instance: SparseRecoveryInstance,
    params: dict[str, Any] | AlgorithmParams | None = None,
    x0: np.ndarray | None = None,
    seed: int = 0,
) -> AlgoResult:
    """Run exact cyclic PCD using CSC column access and incremental caches."""

    # Optional recording hook; it does not participate in coordinate selection
    # or stopping.  Campaign timing includes the hook's checkpoint-copy cost.
    iterate_callback = params.get("iterate_callback") if isinstance(params, dict) else None

    if isinstance(params, AlgorithmParams):
        p = params
    else:
        resolved_params = dict(params or {})
        resolved_params.setdefault("max_iter", DEFAULT_MAX_COORDINATE_UPDATES)
        p = AlgorithmParams.from_mapping(resolved_params)
    window_per_sweep = bool(params.get("window_per_sweep", False)) if isinstance(params, dict) else False
    x = initial_x(instance, x0, seed)

    # PCD is column-oriented.  The conversion and other immutable setup match
    # the existing convention of excluding algorithm precomputations from the
    # measured iterative runtime.
    G_csc = sparse.csc_matrix(instance.G, dtype=float, copy=True)
    G_csc.sum_duplicates()
    G_csc.sort_indices()
    lipschitz = coordinate_lipschitz(G_csc)
    residual = matvec(G_csc, x) - instance.y
    abs_x = np.abs(x)
    topk_workspace = np.empty_like(abs_x)

    least_squares = 0.5 * float(residual @ residual)
    l1_norm = float(np.sum(abs_x))
    topk_sum = topk_abs_sum(x, instance.k)
    rows: list[dict[str, Any]] = []
    rel_window = RelativeDecreaseWindow(p.window_v)
    cache_refreshes = 0
    start = time.perf_counter()
    deadline = effective_deadline(start, p)

    try:
        prev_obj = _cached_history_row(
            rows,
            0,
            start,
            least_squares,
            l1_norm,
            topk_sum,
            instance.gamma,
            p.denom_tol,
            np.nan,
            0.0,
            "initial",
        )
        if iterate_callback is not None:
            iterate_callback(x, 0, float(rows[-1]["time_sec"]))
    except DenominatorZeroError as exc:
        return failed_result(instance, x, rows, start, "pcd_new", "denominator_zero", str(exc))

    stop_reason = "max_iter"
    sweep_start_objective = prev_obj
    for iteration in range(1, p.max_iter + 1):
        if time.perf_counter() >= deadline:
            stop_reason = "time_limit"
            break
        coordinate = (iteration - 1) % instance.n
        old_xi = float(x[coordinate])
        column_start = int(G_csc.indptr[coordinate])
        column_end = int(G_csc.indptr[coordinate + 1])
        row_indices = G_csc.indices[column_start:column_end]
        column_values = G_csc.data[column_start:column_end]

        b = float(column_values @ residual[row_indices])
        a = float(lipschitz[coordinate] + p.theta)
        tau = float(instance.gamma * prev_obj)
        lower, upper = _coordinate_bounds(old_xi, instance.vartheta)
        topk_other_state = _topk_other_state_from_abs(
            abs_x,
            coordinate,
            instance.k,
            topk_workspace,
        )
        sub = solve_pcd_subproblem(
            x,
            coordinate,
            a,
            b,
            instance.gamma,
            tau,
            instance.k,
            lower,
            upper,
            l1_before=l1_norm,
            topk_other_state=topk_other_state,
        )
        if sub.l1_after is None or sub.topk_after is None:
            raise RuntimeError("optimized PCD subproblem did not return reusable objective state")
        if time.perf_counter() >= deadline:
            stop_reason = "time_limit"
            break

        eta = float(sub.eta)
        candidate_topk = float(sub.topk_after)
        candidate_denominator = float(instance.gamma * candidate_topk)
        if not np.isfinite(candidate_denominator) or candidate_denominator <= p.denom_tol:
            message = (
                f"denominator gamma*topk_abs_sum(x,k)={candidate_denominator:.3e} "
                f"is <= denom_tol={p.denom_tol:.3e}"
            )
            return failed_result(instance, x, rows, start, "pcd_new", "denominator_zero", message)

        # b is G_i^T r before the update, so this is the exact quadratic
        # identity for 0.5*||r + eta*G_i||^2.
        least_squares += eta * b + 0.5 * eta * eta * float(lipschitz[coordinate])
        x[coordinate] = old_xi + eta
        abs_x[coordinate] = abs(x[coordinate])
        if eta != 0.0 and row_indices.size:
            residual[row_indices] += eta * column_values
        l1_norm = float(sub.l1_after)
        topk_sum = candidate_topk

        # Re-anchor once per cyclic sweep.  This bounds floating-point drift
        # without restoring the per-coordinate full matvec being removed.
        if iteration % instance.n == 0:
            residual = matvec(G_csc, x) - instance.y
            least_squares = 0.5 * float(residual @ residual)
            l1_norm = float(np.sum(abs_x))
            topk_sum = topk_abs_sum(x, instance.k)
            cache_refreshes += 1

        step_norm = abs(eta)
        try:
            new_obj = _cached_history_row(
                rows,
                iteration,
                start,
                least_squares,
                l1_norm,
                topk_sum,
                instance.gamma,
                p.denom_tol,
                0.0,
                step_norm,
                "updated",
                lambda_t=prev_obj,
                tau=tau,
                coordinate=coordinate,
                eta=eta,
                subproblem_value=sub.value,
                n_candidates=sub.n_candidates,
            )
            if iterate_callback is not None:
                iterate_callback(x, iteration, float(rows[-1]["time_sec"]))
        except DenominatorZeroError as exc:
            return failed_result(instance, x, rows, start, "pcd_new", "denominator_zero", str(exc))

        rel = float((prev_obj - new_obj) / max(1.0, prev_obj))
        rows[-1]["rel_decrease"] = rel
        if window_per_sweep:
            rows[-1]["window_eligible"] = bool(iteration % instance.n == 0)
            if rows[-1]["window_eligible"]:
                sweep_rel = (sweep_start_objective-new_obj)/max(1.0,abs(sweep_start_objective))
                rel_window.append(sweep_rel)
                rows[-1]["window_relative_change"] = abs(sweep_rel)
                sweep_start_objective = new_obj
        else:
            rel_window.append(rel)
        prev_obj = new_obj
        maybe_stop = check_stop_running(
            iteration, start, rel_window, p,
            enable_window_stopping=iteration % instance.n == 0,
        )
        if maybe_stop:
            stop_reason = maybe_stop
            break

    return finalize_result(
        instance,
        x,
        rows,
        start,
        "pcd_new",
        stop_reason,
        extra={
            "iteration_semantics": "coordinate_updates",
            "matrix_storage": "CSC",
            "column_access": "CSC data/indices",
            "objective_update": "incremental least-squares/l1 with accepted top-k reuse",
            "cache_refresh_rule": "once per cyclic sweep",
            "cache_refreshes": int(cache_refreshes),
            "max_coordinate_updates": int(p.max_iter),
            "time_limit_sec": float(p.time_limit_sec),
        },
    )


__all__ = ["DEFAULT_MAX_COORDINATE_UPDATES", "run_algorithm"]
