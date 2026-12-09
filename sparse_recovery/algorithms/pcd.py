from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from sparse_recovery.common import AlgoResult, AlgorithmParams, SparseRecoveryInstance, matvec
from sparse_recovery.model import (
    DenominatorZeroError,
    coordinate_lipschitz,
    grad_f,
    topk_abs_sum,
    topk_active_indices,
)

from ._base import (
    RelativeDecreaseWindow,
    append_history,
    check_stop_running,
    failed_result,
    finalize_result,
    initial_x,
)


@dataclass
class PCDSubproblemResult:
    eta: float
    value: float
    n_candidates: int
    breakpoints: list[float]
    candidates: list[float]
    l1_after: float | None = None
    topk_after: float | None = None


def pcd_subproblem_value(x: np.ndarray, i: int, eta: float, a: float, b: float, gamma: float, tau: float, k: int) -> float:
    z = np.asarray(x, dtype=float).reshape(-1).copy()
    z[i] += eta
    return float(0.5 * a * eta * eta + b * eta + gamma * np.linalg.norm(z, 1) - tau * topk_abs_sum(z, k))


def _unique_sorted(values: Iterable[float], tol: float = 1e-12) -> list[float]:
    finite = sorted(float(v) for v in values if np.isfinite(v))
    out: list[float] = []
    for value in finite:
        if not out or abs(value - out[-1]) > tol:
            out.append(value)
    return out


def _inside(value: float, lower: float, upper: float, tol: float = 1e-12) -> bool:
    return value >= lower - tol and value <= upper + tol


def _clip(value: float, lower: float, upper: float) -> float:
    if np.isfinite(lower):
        value = max(value, lower)
    if np.isfinite(upper):
        value = min(value, upper)
    return float(value)


def _sample_interval(lo: float, hi: float) -> float:
    if np.isneginf(lo) and np.isposinf(hi):
        return 0.0
    if np.isneginf(lo):
        return hi - 1.0
    if np.isposinf(hi):
        return lo + 1.0
    return 0.5 * (lo + hi)


def _stationary_for_interval(x: np.ndarray, i: int, sample_eta: float, a: float, b: float, gamma: float, tau: float, k: int) -> float:
    z = x.copy()
    z[i] += sample_eta
    sign_i = float(np.sign(z[i]))
    if sign_i == 0.0:
        sign_i = 1.0
    active = set(int(idx) for idx in topk_active_indices(z, k))
    topk_slope = sign_i if i in active else 0.0
    linear = b + gamma * sign_i - tau * topk_slope
    return float(-linear / a)


def solve_pcd_strict_subproblem(
    x: np.ndarray,
    i: int,
    a: float,
    b: float,
    gamma: float,
    tau: float,
    k: int,
    lower: float,
    upper: float,
) -> PCDSubproblemResult:
    x = np.asarray(x, dtype=float).reshape(-1)
    if a <= 0:
        raise ValueError("a must be positive for the PCD subproblem")
    raw_breakpoints: list[float] = [-x[i]]
    for j, value in enumerate(x):
        if j == i:
            continue
        radius = abs(float(value))
        raw_breakpoints.append(radius - x[i])
        raw_breakpoints.append(-radius - x[i])
    breakpoints = _unique_sorted(bp for bp in raw_breakpoints if _inside(bp, lower, upper))

    candidates: list[float] = []
    if np.isfinite(lower):
        candidates.append(float(lower))
    if np.isfinite(upper):
        candidates.append(float(upper))
    candidates.extend(breakpoints)

    interior_breaks = [bp for bp in breakpoints if bp > lower + 1e-12 and bp < upper - 1e-12]
    edges = [float(lower)] + interior_breaks + [float(upper)]
    for lo, hi in zip(edges[:-1], edges[1:]):
        if np.isfinite(lo) and np.isfinite(hi) and hi - lo <= 1e-12:
            continue
        sample = _sample_interval(lo, hi)
        eta_star = _stationary_for_interval(x, i, sample, a, b, gamma, tau, k)
        if _inside(eta_star, lo, hi) and _inside(eta_star, lower, upper):
            candidates.append(_clip(eta_star, lower, upper))
    if not candidates:
        candidates.append(_clip(0.0, lower, upper))

    candidates = _unique_sorted(candidates)
    scored = [(pcd_subproblem_value(x, i, eta, a, b, gamma, tau, k), eta) for eta in candidates]
    best_value, best_eta = min(scored, key=lambda item: (round(item[0], 14), item[1]))
    return PCDSubproblemResult(
        eta=float(best_eta),
        value=float(best_value),
        n_candidates=len(candidates),
        breakpoints=breakpoints,
        candidates=candidates,
    )


def solve_pcd_matlab_compat_subproblem(
    x: np.ndarray,
    i: int,
    a: float,
    b: float,
    gamma: float,
    tau: float,
    k: int,
    lower: float,
    upper: float,
) -> PCDSubproblemResult:
    x = np.asarray(x, dtype=float).reshape(-1)
    raw = [
        (tau - gamma - b) / a,
        (gamma - tau - b) / a,
        (-gamma - b) / a,
        (gamma - b) / a,
        -x[i],
    ]
    if np.isfinite(lower):
        raw.append(float(lower))
    if np.isfinite(upper):
        raw.append(float(upper))
    candidates = _unique_sorted(_clip(v, lower, upper) for v in raw if np.isfinite(v))
    scored = [(pcd_subproblem_value(x, i, eta, a, b, gamma, tau, k), eta) for eta in candidates]
    best_value, best_eta = min(scored, key=lambda item: (round(item[0], 14), item[1]))
    return PCDSubproblemResult(
        eta=float(best_eta),
        value=float(best_value),
        n_candidates=len(candidates),
        breakpoints=candidates,
        candidates=candidates,
    )


def _topk_other_sums_and_threshold(x: np.ndarray, i: int, k: int) -> tuple[float, float, float | None]:
    n = x.size
    k = int(k)
    if n <= 1:
        return 0.0, 0.0, None

    other_abs = np.abs(np.delete(x, i))
    m = other_abs.size

    if k <= 0 or m == 0:
        return 0.0, 0.0, None
    if k >= n:
        total = float(np.sum(other_abs))
        return total, total, None

    # One partition suffices: the smallest value in the k largest entries of
    # x_{-i} is the membership threshold, and removing it gives the (k-1)-sum.
    pivot = m - k
    largest = np.partition(other_abs, pivot)[pivot:]
    top_k = float(np.sum(largest))
    rho = float(np.min(largest))
    return top_k, float(top_k - rho), rho


def solve_pcd_subproblem(
    x: np.ndarray,
    i: int,
    a: float,
    b: float,
    gamma: float,
    tau: float,
    k: int,
    lower: float,
    upper: float,
    *,
    l1_before: float | None = None,
    topk_other_state: tuple[float, float, float | None] | None = None,
) -> PCDSubproblemResult:
    x = np.asarray(x, dtype=float).reshape(-1)
    if a <= 0:
        raise ValueError("a must be positive for the PCD subproblem")

    x_i = float(x[i])
    k = int(k)
    if l1_before is None:
        other_l1 = float(np.sum(np.abs(x)) - abs(x_i))
    else:
        other_l1 = float(l1_before - abs(x_i))
    if topk_other_state is None:
        top_k_other, top_k_minus_1_other, rho = _topk_other_sums_and_threshold(x, i, k)
    else:
        top_k_other, top_k_minus_1_other, rho = topk_other_state

    breakpoints: list[float] = []
    if np.isfinite(lower):
        breakpoints.append(float(lower))
    if np.isfinite(upper):
        breakpoints.append(float(upper))
    breakpoints.append(-x_i)
    if rho is not None:
        breakpoints.append(rho - x_i)
        breakpoints.append(-rho - x_i)
    breakpoints = _unique_sorted(bp for bp in breakpoints if _inside(bp, lower, upper))

    raw_candidates = [
        (tau - gamma - b) / a,
        (gamma - tau - b) / a,
        (-gamma - b) / a,
        (gamma - b) / a,
        -x_i,
    ]
    if np.isfinite(lower):
        raw_candidates.append(float(lower))
    if np.isfinite(upper):
        raw_candidates.append(float(upper))
    candidates = _unique_sorted(_clip(v, lower, upper) for v in raw_candidates if np.isfinite(v))
    if not candidates:
        candidates.append(_clip(0.0, lower, upper))

    def value_at(eta: float) -> float:
        t_abs = abs(x_i + eta)
        if k <= 0:
            topk = 0.0
        elif k >= x.size:
            topk = top_k_other + t_abs
        else:
            topk = max(top_k_other, top_k_minus_1_other + t_abs)
        return float(0.5 * a * eta * eta + b * eta + gamma * (other_l1 + t_abs) - tau * topk)

    scored = [(value_at(eta), eta) for eta in candidates]
    best_value, best_eta = min(scored, key=lambda item: (round(item[0], 14), item[1]))
    best_abs = abs(x_i + best_eta)
    if k <= 0:
        topk_after = 0.0
    elif k >= x.size:
        topk_after = top_k_other + best_abs
    else:
        topk_after = max(top_k_other, top_k_minus_1_other + best_abs)
    return PCDSubproblemResult(
        eta=float(best_eta),
        value=float(best_value),
        n_candidates=len(candidates),
        breakpoints=breakpoints,
        candidates=candidates,
        l1_after=float(other_l1 + best_abs),
        topk_after=float(topk_after),
    )


def _coordinate_bounds(x_i: float, vartheta: float) -> tuple[float, float]:
    if np.isinf(vartheta):
        return -np.inf, np.inf
    return -float(vartheta) - float(x_i), float(vartheta) - float(x_i)


def _run_pcd(
    algorithm: str,
    instance: SparseRecoveryInstance,
    params: dict[str, Any] | AlgorithmParams | None = None,
    x0: np.ndarray | None = None,
    seed: int = 0,
) -> AlgoResult:
    p = params if isinstance(params, AlgorithmParams) else AlgorithmParams.from_mapping(params)
    x = initial_x(instance, x0, seed)
    rows: list[dict[str, Any]] = []
    rel_window = RelativeDecreaseWindow(p.window_v)
    lipschitz = coordinate_lipschitz(instance.G)
    Gx = matvec(instance.G, x)
    start = time.perf_counter()

    try:
        prev_obj, _, _ = append_history(rows, 0, start, instance, x, np.nan, 0.0, "initial", p.denom_tol)
    except DenominatorZeroError as exc:
        return failed_result(instance, x, rows, start, algorithm, "denominator_zero", str(exc))

    stop_reason = "max_iter"
    solver = solve_pcd_subproblem if algorithm == "pcd_strict" else solve_pcd_matlab_compat_subproblem
    for iteration in range(1, p.max_iter + 1):
        coordinate = (iteration - 1) % instance.n
        old_xi = float(x[coordinate])
        old = x.copy()
        if algorithm == "pcd_matlab_compat":
            a = float(lipschitz[coordinate] + p.matlab_coord_regularization)
        else:
            a = float(lipschitz[coordinate] + p.theta)
        residual = Gx - instance.y
        column = instance.G[:, coordinate]
        if hasattr(column, "toarray"):
            column_vec = np.asarray(column.toarray(), dtype=float).reshape(-1)
        else:
            column_vec = np.asarray(column, dtype=float).reshape(-1)
        b = float(column_vec @ residual)
        tau = float(instance.gamma * prev_obj)
        lower, upper = _coordinate_bounds(x[coordinate], instance.vartheta)
        sub = solver(x, coordinate, a, b, instance.gamma, tau, instance.k, lower, upper)
        eta = float(sub.eta)
        x[coordinate] = old_xi + eta
        Gx = Gx + eta * column_vec
        step_norm = abs(eta)
        try:
            new_obj, _, _ = append_history(
                rows,
                iteration,
                start,
                instance,
                x,
                0.0,
                step_norm,
                "updated",
                p.denom_tol,
                lambda_t=prev_obj,
                tau=tau,
                coordinate=coordinate,
                eta=eta,
                subproblem_value=sub.value,
                n_candidates=sub.n_candidates,
            )
        except DenominatorZeroError as exc:
            return failed_result(instance, old, rows, start, algorithm, "denominator_zero", str(exc))
        rel = (prev_obj - new_obj) / max(1.0, prev_obj)
        rows[-1]["rel_decrease"] = float(rel)
        rel_window.append(float(rel))
        prev_obj = new_obj
        maybe_stop = check_stop_running(iteration, start, rel_window, p)
        if maybe_stop:
            stop_reason = maybe_stop
            break
    return finalize_result(instance, x, rows, start, algorithm, stop_reason)


def run_pcd_strict(
    instance: SparseRecoveryInstance,
    params: dict[str, Any] | AlgorithmParams | None = None,
    x0: np.ndarray | None = None,
    seed: int = 0,
) -> AlgoResult:
    return _run_pcd("pcd_strict", instance, params, x0, seed)


def run_pcd_matlab_compat(
    instance: SparseRecoveryInstance,
    params: dict[str, Any] | AlgorithmParams | None = None,
    x0: np.ndarray | None = None,
    seed: int = 0,
) -> AlgoResult:
    return _run_pcd("pcd_matlab_compat", instance, params, x0, seed)


def run_algorithm(
    instance: SparseRecoveryInstance,
    params: dict[str, Any] | AlgorithmParams | None = None,
    x0: np.ndarray | None = None,
    seed: int = 0,
    mode: str = "strict",
) -> AlgoResult:
    if mode == "matlab_compat":
        return run_pcd_matlab_compat(instance, params, x0, seed)
    return run_pcd_strict(instance, params, x0, seed)
