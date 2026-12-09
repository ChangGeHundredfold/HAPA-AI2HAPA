from __future__ import annotations

"""Sparse-recovery implementation of manuscript HAPA.

The fixed-curvature proximal update and two-phase control flow follow HAPA.
Phase II uses an exact, output-sensitive enumeration of the complete signed
finite-max set J_eta(x_k).
"""

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from scipy import sparse

from sparse_recovery.common import (
    AlgoResult,
    AlgorithmParams,
    SparseRecoveryInstance,
    matvec,
    spectral_norm_squared,
)
from sparse_recovery.model import DenominatorZeroError, denominator_g, numerator_phi, topk_active_indices

from ._base import RelativeDecreaseWindow, check_stop_running, effective_deadline, failed_result, finalize_result, initial_x
from .hfdca_common import (
    DenominatorBranch,
    HAPAParams,
    SubproblemResult,
    denominator_branch_from_indices,
    iter_denominator_eta_active_branches,
    ensure_positive_denominator,
    hapa_prox_l1_box,
    solve_hapa_surrogate_subproblem,
)


@dataclass(frozen=True)
class PointState:
    x: np.ndarray
    residual: np.ndarray
    numerator: float
    denominator: float
    objective: float
    active_indices: np.ndarray
    active_signs: np.ndarray
    least_squares: float = float('nan')
    regularization: float = float('nan')


def _positive_initial_x(
    instance: SparseRecoveryInstance,
    x0: np.ndarray | None,
    seed: int,
    denom_tol: float,
) -> np.ndarray:
    x = initial_x(instance, x0, seed)
    ensure_positive_denominator(x, instance.gamma, instance.k, denom_tol)
    return x


def _cached_transpose(G):
    """Return a transpose optimized for repeated sparse matrix-vector products."""

    transposed = G.T
    if sparse.issparse(transposed):
        return transposed.tocsr(copy=False)
    return transposed


def _numerator_from_residual(x: np.ndarray, residual: np.ndarray, gamma: float) -> float:
    least_squares = 0.5 * float(residual @ residual)
    regularization = float(gamma) * float(np.sum(np.abs(x)))
    return least_squares + regularization


def _evaluate_point(
    instance: SparseRecoveryInstance,
    x: np.ndarray,
    denom_tol: float,
    residual: np.ndarray | None = None,
    *,
    require_positive_denominator: bool = True,
    regularization: float | None = None,
) -> PointState:
    x = np.asarray(x, dtype=float).reshape(-1)
    if residual is None:
        residual = matvec(instance.G, x) - instance.y
    else:
        residual = np.asarray(residual, dtype=float).reshape(-1)

    least_squares = 0.5 * float(residual @ residual)
    regularization = (float(instance.gamma)*float(np.sum(np.abs(x)))) if regularization is None else regularization
    numerator = least_squares + regularization
    selected = topk_active_indices(x, instance.k)
    denominator = float(instance.gamma) * float(np.sum(np.abs(x[selected])))
    active_indices = np.sort(selected)
    active_signs = np.sign(x[active_indices])
    active_signs[active_signs == 0.0] = 1.0
    objective = (
        float(numerator) / float(denominator)
        if np.isfinite(denominator) and denominator > denom_tol
        else float("inf")
    )
    if require_positive_denominator and not np.isfinite(objective):
        raise DenominatorZeroError(
            f"nonfinite objective or denominator {denominator:.3e} <= {denom_tol:.3e}"
        )
    return PointState(
        x=x,
        residual=residual,
        numerator=float(numerator),
        denominator=float(denominator),
        objective=objective,
        active_indices=active_indices,
        active_signs=active_signs,
        least_squares=least_squares,
        regularization=regularization,
    )


def _state_or_none(instance: SparseRecoveryInstance, x: np.ndarray, denom_tol: float) -> PointState | None:
    try:
        return _evaluate_point(instance, x, denom_tol)
    except DenominatorZeroError:
        return None


def _append_cached_history(
    rows: list[dict[str, Any]],
    iteration: int,
    start_time: float,
    state: PointState,
    rel_decrease: float,
    step_norm: float,
    status_detail: str,
    **extra: Any,
) -> None:
    row = {
        "iter": int(iteration),
        "time_sec": float(time.perf_counter() - start_time),
        "objective": float(state.objective),
        "numerator": float(state.numerator),
        "denominator": float(state.denominator),
        "rel_decrease": float(rel_decrease),
        "step_norm": float(step_norm),
        "status_detail": status_detail,
        "window_eligible": status_detail not in {"initial", "stationarity_tolerance", "surrogate_gap_return", "phase_ii_in_place_tolerance_reduced"},
    }
    row.update(extra)
    rows.append(row)


def _p_value(instance: SparseRecoveryInstance, x: np.ndarray, theta: float) -> tuple[float, float, float]:
    numerator = numerator_phi(x, instance.G, instance.y, instance.gamma)
    denominator = denominator_g(x, instance.gamma, instance.k)
    return numerator - float(theta) * denominator, numerator, denominator


def _parametric_descent(numerator: float, denominator: float, theta: float) -> float:
    return float(theta) * float(denominator) - float(numerator)


def _candidate_descent_from_state(state: PointState, theta: float) -> float:
    return _parametric_descent(state.numerator, state.denominator, theta)


def _candidate_descent(instance: SparseRecoveryInstance, x: np.ndarray, theta: float) -> tuple[float, float, float]:
    p_value, numerator, denominator = _p_value(instance, x, theta)
    return -float(p_value), numerator, denominator


def _nan_history_fields() -> dict[str, Any]:
    return {
        "subproblem_status": "not_run",
        "subproblem_objective": np.nan,
        "subproblem_iterations": 0,
        "subproblem_residual": np.nan,
        "dc_gap": np.nan,
        "theta_k": np.nan,
        "tau": np.nan,
        "epsilon_k": np.nan,
        "lambda_k": np.nan,
        "beta": np.nan,
        "line_search_trials": np.nan,
        "accepted_by_line_search": np.nan,
        "denominator_before": np.nan,
        "denominator_after": np.nan,
        "numerator_before": np.nan,
        "numerator_after": np.nan,
        "screening_policy": "not_run",
        "phase_ii_branches_checked": 0,
        "phase_ii_best_delta": np.nan,
        "phase_ii_best_branch_value": np.nan,
    }


def _solve_branch_subproblem(
    instance: SparseRecoveryInstance,
    base: np.ndarray,
    grad_base: np.ndarray,
    theta: float,
    branch: DenominatorBranch,
    tau: float,
    *,
    compute_branch_surrogate: bool = True,
) -> SubproblemResult:
    indices = branch.index_array
    signs = branch.sign_array
    linear_term = _branch_linear_term(instance, grad_base, theta, indices, signs)
    sub = solve_hapa_surrogate_subproblem(base, linear_term, instance.gamma, tau, instance.vartheta)
    sub.extra.update(
        {
            "branch_indices": branch.indices,
            "branch_signs": branch.signs,
            "branch_value": branch.value,
        }
    )
    if compute_branch_surrogate:
        diff = sub.x - base
        sub.extra["branch_surrogate_value"] = (
            float(instance.gamma) * float(np.linalg.norm(sub.x, 1))
            + float(linear_term @ diff)
            + 0.5 * float(tau) * float(diff @ diff)
            - float(theta) * float(branch.value)
        )
    return sub


def _branch_linear_term(
    instance: SparseRecoveryInstance,
    grad_base: np.ndarray,
    theta: float,
    indices: np.ndarray,
    signs: np.ndarray,
) -> np.ndarray:
    linear_term = np.asarray(grad_base, dtype=float).copy()
    if indices.size:
        linear_term[indices] -= float(theta) * float(instance.gamma) * signs
    return linear_term


def _solve_cached_active_subproblem(
    instance: SparseRecoveryInstance,
    state: PointState,
    grad_base: np.ndarray,
    theta: float,
    tau: float,
) -> np.ndarray:
    """Return the exact Phase-I candidate without redundant diagnostics."""

    indices = state.active_indices
    linear_term = _branch_linear_term(
        instance, grad_base, theta, indices, state.active_signs
    )
    return hapa_prox_l1_box(
        state.x - linear_term / float(tau),
        instance.gamma / float(tau),
        instance.vartheta,
    )


def _ensure_branch_surrogate_value(
    instance: SparseRecoveryInstance,
    base: np.ndarray,
    grad_base: np.ndarray,
    theta: float,
    branch: DenominatorBranch,
    tau: float,
    sub: SubproblemResult,
) -> float:
    cached = sub.extra.get("branch_surrogate_value")
    if cached is not None:
        return float(cached)
    linear_term = np.asarray(grad_base, dtype=float).copy()
    if branch.indices:
        indices = np.asarray(branch.indices, dtype=int)
        linear_term[indices] -= (
            float(theta)
            * float(instance.gamma)
            * np.asarray(branch.signs, dtype=float)
        )
    diff = sub.x - base
    value = (
        float(instance.gamma) * float(np.linalg.norm(sub.x, 1))
        + float(linear_term @ diff)
        + 0.5 * float(tau) * float(diff @ diff)
        - float(theta) * float(branch.value)
    )
    sub.extra["branch_surrogate_value"] = value
    return float(value)


def _select_phase_ii_candidate(
    instance: SparseRecoveryInstance,
    base: np.ndarray,
    grad_base: np.ndarray,
    theta: float,
    primary_branch: DenominatorBranch,
    tau: float,
    eta: float,
    epsilon_k: float,
    primary_sub: SubproblemResult | None = None,
    primary_delta: float | None = None,
    deadline: float = float("inf"),
    force_full_scan: bool = False,
    counters: dict | None = None,
    denom_tol: float = 0.0,
    primary_usable: bool | None = None,
) -> tuple[SubproblemResult, float, str, int]:
    best_sub = primary_sub
    if best_sub is None:
        best_sub = _solve_branch_subproblem(instance, base, grad_base, theta, primary_branch, tau)
    best_delta = float(primary_delta) if primary_delta is not None else _candidate_descent(instance, best_sub.x, theta)[0]

    best_q = _ensure_branch_surrogate_value(
        instance, base, grad_base, theta, primary_branch, tau, best_sub
    )
    branches_checked = 0
    if primary_usable is None:
        primary_usable = denominator_g(best_sub.x, instance.gamma, instance.k) > denom_tol
    first_descent = (best_sub, best_delta) if primary_usable and best_delta > float(epsilon_k) else None

    for branch in iter_denominator_eta_active_branches(base, instance.gamma, instance.k, eta):
        if time.perf_counter() >= deadline:
            raise TimeoutError("time limit during eta-active scan")
        # Cached branch values can differ by one rounding unit; identity
        # is the signed support, independent of how its value was summed.
        if (branch.indices, branch.signs) == (primary_branch.indices, primary_branch.signs):
            continue
        sub = _solve_branch_subproblem(instance, base, grad_base, theta, branch, tau)
        if counters is not None:
            counters["total_surrogate_solves"] += 1
        branches_checked += 1
        delta, numerator, denominator = _candidate_descent(instance, sub.x, theta)
        branch_q = _ensure_branch_surrogate_value(
            instance, base, grad_base, theta, branch, tau, sub
        )
        if branch_q < best_q:
            best_q = branch_q
            best_delta = delta
            best_sub = sub
        if (
            np.isfinite(denominator) and denominator > denom_tol
            and np.isfinite(numerator / denominator)
            and delta > float(epsilon_k)
        ):
            if first_descent is None:
                first_descent = (sub, delta)
            if not force_full_scan:
                return sub, delta, "phase_ii_descent", branches_checked

    if counters is not None:
        counters["completed_scans"] += 1
    if first_descent is not None:
        return first_descent[0], first_descent[1], "phase_ii_descent", branches_checked
    if branches_checked == 0:
        return best_sub, best_delta, "phase_ii_no_extra_branches", 0
    return best_sub, best_delta, "phase_ii_exhausted", branches_checked


def run_algorithm(
    instance: SparseRecoveryInstance,
    params: dict[str, Any] | AlgorithmParams | HAPAParams | None = None,
    x0: np.ndarray | None = None,
    seed: int = 0,
    *,
    _algorithm_name: str = "hapa",
) -> AlgoResult:
    p = params if isinstance(params, HAPAParams) else HAPAParams.from_mapping(
        vars(params) if isinstance(params, AlgorithmParams) else params
    )
    algorithm = str(_algorithm_name)
    Lf = spectral_norm_squared(instance.G)
    resolved = p.resolved(Lf, algorithm=algorithm)
    tau = float(resolved["tau"])
    x = _positive_initial_x(instance, x0, seed, p.denom_tol)
    # SparseMatrix.T is CSC when G is CSR.  Repeated vector products are
    # materially faster with a one-time CSR conversion, while preserving the
    # exact sparse transpose and avoiding any dense copy.
    transposed_G = _cached_transpose(instance.G)
    rows: list[dict[str, Any]] = []
    rel_window = RelativeDecreaseWindow(p.window_v)

    epsilon_k = float(p.initial_stationarity_epsilon)
    start = time.perf_counter()
    try:
        current_state = _evaluate_point(instance, x, p.denom_tol)
        if p.diagnostic_history:
            _append_cached_history(
                rows,
                0,
                start,
                current_state,
                np.nan,
                0.0,
                "initial",
                **_nan_history_fields(),
            )
        else:
            _append_cached_history(rows, 0, start, current_state, np.nan, 0.0, 'initial')
    except DenominatorZeroError as exc:
        return failed_result(instance, x, rows, start, algorithm, "denominator_zero", str(exc))

    stop_reason = "max_iter"
    counters = {"total_surrogate_solves": 0, "completed_scans": 0, "early_acceptances": 0}

    deadline = effective_deadline(start, p)
    for iteration in range(1, int(p.max_iter) + 1):
        if time.perf_counter() >= deadline:
            stop_reason = "time_limit"
            break
        # Read all quantities at x_k from the cached state.
        old_state = current_state
        old = old_state.x.copy()
        theta_k = float(old_state.objective)
        numerator_before = float(old_state.numerator)
        denominator_before = float(old_state.denominator)

        # Solve the primary branch surrogate once.
        grad_old = np.asarray(transposed_G @ old_state.residual, dtype=float).reshape(-1)
        candidate = _solve_cached_active_subproblem(
            instance,
            old_state,
            grad_old,
            theta_k,
            tau,
        )
        counters["total_surrogate_solves"] += 1
        sub: SubproblemResult | None = None

        candidate_state = _evaluate_point(
            instance, candidate, p.denom_tol, require_positive_denominator=False
        )
        primary_usable = bool(np.isfinite(candidate_state.objective))

        delta = _candidate_descent_from_state(candidate_state, theta_k)
        accepted_state = candidate_state
        reported_candidate_state = candidate_state
        phase_ii_branches_checked = 0
        phase_ii_best_delta = np.nan
        phase_ii_best_branch_value = np.nan

        if primary_usable and delta > epsilon_k and not p.force_full_scan:
            status_detail = "phase_i_descent"
            counters["early_acceptances"] += 1
        else:
            primary_branch = denominator_branch_from_indices(
                old_state.x,
                instance.gamma,
                old_state.active_indices,
                signs=old_state.active_signs,
                value=old_state.denominator,
                assume_sorted=True,
            )
            sub = SubproblemResult(
                x=candidate, objective=float("nan"), status="exact", iterations=1,
                residual=0.0, initial_residual=float("nan"), step_size=1.0 / tau,
                residual_history=[0.0],
                extra={"branch_indices": primary_branch.indices,
                       "branch_signs": primary_branch.signs,
                       "branch_value": primary_branch.value},
            )
            try:
                phase_ii_sub, phase_ii_delta, phase_ii_status, phase_ii_branches_checked = _select_phase_ii_candidate(
                    instance,
                    old_state.x,
                    grad_old,
                    theta_k,
                    primary_branch,
                    tau,
                    p.active_set_eta,
                    epsilon_k,
                    primary_sub=sub,
                    primary_delta=delta,
                    deadline=deadline,
                    force_full_scan=p.force_full_scan,
                    counters=counters,
                    denom_tol=p.denom_tol,
                    primary_usable=primary_usable,
                )
            except TimeoutError:
                stop_reason = "time_limit"
                break
            phase_ii_best_delta = float(phase_ii_delta)
            phase_ii_best_branch_value = float(phase_ii_sub.extra.get("branch_value", np.nan))
            if phase_ii_sub is sub:
                phase_ii_state = candidate_state
            else:
                phase_ii_state = _evaluate_point(
                    instance, phase_ii_sub.x, p.denom_tol, require_positive_denominator=False
                )
            if not np.isfinite(phase_ii_state.objective):
                return failed_result(
                    instance, old, rows, start, algorithm, "denominator_floor",
                    "The selected surrogate candidate has no finite objective above the denominator floor",
                )
            sub = phase_ii_sub
            delta = _candidate_descent_from_state(phase_ii_state, theta_k)
            reported_candidate_state = phase_ii_state
            if phase_ii_status == "phase_ii_descent":
                accepted_state = phase_ii_state
                status_detail = "phase_ii_descent"
            elif np.isfinite(phase_ii_delta) and phase_ii_delta <= p.stationarity_epsilon:
                accepted_state = old_state
                status_detail = "stationarity_tolerance"
                stop_reason = "stationarity_tolerance"
            else:
                accepted_state = phase_ii_state
                epsilon_k = epsilon_k / float(p.tolerance_decay)
                status_detail = "phase_ii_tolerance_reduced"

        if time.perf_counter() >= deadline:
            stop_reason = "time_limit"
            break
        step_norm = float(np.linalg.norm(accepted_state.x - old_state.x))
        if p.diagnostic_history:
            _append_cached_history(
                rows,
                iteration,
                start,
                accepted_state,
                0.0,
                step_norm,
                status_detail,
                subproblem_status=sub.status if sub is not None else "converged",
                subproblem_objective=sub.objective if sub is not None else np.nan,
                subproblem_iterations=sub.iterations if sub is not None else 1,
                subproblem_residual=sub.residual if sub is not None else 0.0,
                dc_gap=np.nan,
                theta_k=theta_k,
                tau=tau,
                epsilon_k=epsilon_k,
                lambda_k=theta_k,
                beta=np.nan,
                line_search_trials=np.nan,
                accepted_by_line_search=np.nan,
                denominator_before=denominator_before,
                denominator_after=reported_candidate_state.denominator,
                numerator_before=numerator_before,
                numerator_after=reported_candidate_state.numerator,
                parametric_descent=delta,
                screening_policy="exact_eta_active_branches",
                phase_ii_branches_checked=phase_ii_branches_checked,
                phase_ii_best_delta=phase_ii_best_delta,
                phase_ii_best_branch_value=phase_ii_best_branch_value,
            )
        else:
            _append_cached_history(rows, iteration, start, accepted_state, 0.0, step_norm, status_detail)

        rel = (old_state.objective - accepted_state.objective) / max(1.0, abs(old_state.objective))
        rows[-1]["rel_decrease"] = float(rel)
        if rows[-1]["window_eligible"]:
            rel_window.append(float(rel))
        current_state = accepted_state

        if stop_reason == "stationarity_tolerance":
            break
        maybe_stop = check_stop_running(
            iteration,
            start,
            rel_window,
            p,
            enable_window_stopping=p.enable_window_stopping,
        )
        if maybe_stop:
            stop_reason = maybe_stop
            break

    x = current_state.x
    extra = {
        "resolved_hyperparameters": resolved,
        "screening_policy": "exact_eta_active_branches",
        "dc_gap": "not_implemented",
        "lipschitz_f": float(Lf),
        "mechanism_counts": counters,
        "scan_policy": "full_preserve_first" if p.force_full_scan else "hybrid",
    }
    return finalize_result(instance, x, rows, start, algorithm, stop_reason, extra)
