from __future__ import annotations

import time
import math
from typing import Any

import numpy as np

from sparse_recovery.common import (
    AlgoResult,
    AlgorithmParams,
    SparseRecoveryInstance,
    history_frame,
    soft_threshold,
    spectral_norm_squared,
)
from sparse_recovery.model import (
    DenominatorZeroError,
    denominator_g,
    feasibility_box_violation,
    numerator_phi,
    objective_F,
    project_box,
)


def initial_x(instance: SparseRecoveryInstance, x0: np.ndarray | None, seed: int) -> np.ndarray:
    if x0 is None:
        rng = np.random.default_rng(seed)
        x = 0.1 * rng.standard_normal(instance.n)
    else:
        x = np.asarray(x0, dtype=float).reshape(-1).copy()
    if x.size != instance.n:
        raise ValueError(f"x0 has length {x.size}, expected {instance.n}")
    return project_box(x, instance.vartheta)


def prox_l1_box(a: np.ndarray, gamma_over_l: float, vartheta: float) -> np.ndarray:
    return project_box(soft_threshold(a, gamma_over_l), vartheta)


def objective_parts(instance: SparseRecoveryInstance, x: np.ndarray, denom_tol: float) -> tuple[float, float, float]:
    numerator = numerator_phi(x, instance.G, instance.y, instance.gamma)
    denominator = denominator_g(x, instance.gamma, instance.k)
    if not math.isfinite(denominator) or denominator <= denom_tol:
        raise DenominatorZeroError(
            f"invalid denominator gamma*topk_abs_sum(x,k)={denominator:.3e} (floor {denom_tol:.3e})"
        )
    objective = numerator / denominator
    if not math.isfinite(objective):
        raise DenominatorZeroError("nonfinite fractional objective")
    return objective, numerator, denominator


def append_history(
    rows: list[dict[str, Any]],
    iteration: int,
    start_time: float,
    instance: SparseRecoveryInstance,
    x: np.ndarray,
    rel_decrease: float,
    step_norm: float,
    status_detail: str,
    denom_tol: float,
    **extra: Any,
) -> tuple[float, float, float]:
    objective, numerator, denominator = objective_parts(instance, x, denom_tol)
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
    return objective, numerator, denominator


def stop_status_from_reason(stop_reason: str) -> str:
    if stop_reason in {"window_decrease", "initial", "relative_step", "stationarity_tolerance", "surrogate_gap"}:
        return "success"
    if stop_reason == "time_limit":
        return "time_limit"
    if stop_reason == "max_iter":
        return "max_iter"
    return "failed"


def effective_deadline(start_time: float, params: AlgorithmParams) -> float:
    own_deadline = start_time + float(params.time_limit_sec)
    shared_deadline = getattr(params, "absolute_deadline", None)
    return own_deadline if shared_deadline is None else min(own_deadline, float(shared_deadline))


def check_stop(
    iteration: int,
    start_time: float,
    rel_decreases: list[float],
    params: AlgorithmParams,
) -> str | None:
    if time.perf_counter() >= effective_deadline(start_time, params):
        return "time_limit"
    if getattr(params, "enable_window_stopping", True) and rel_decreases:
        window = rel_decreases[-min(len(rel_decreases), params.window_v) :]
        if float(np.mean(window)) <= params.epsilon:
            return "window_decrease"
    if iteration >= params.max_iter:
        return "max_iter"
    return None


class RelativeDecreaseWindow:
    """O(1)-update window mean for long outer-iteration histories."""

    __slots__ = ("capacity", "values", "total", "start")

    def __init__(self, capacity: int):
        self.capacity = max(1, int(capacity))
        self.values = np.empty(self.capacity, dtype=float)
        self.total = 0.0
        self.start = 0

    def append(self, value: float) -> None:
        value = abs(float(value))
        position = self.start % self.capacity
        if self.start >= self.capacity:
            self.total -= float(self.values[position])
        self.values[position] = float(value)
        self.total += float(value)
        self.start += 1

    @property
    def count(self) -> int:
        return min(self.start, self.capacity)

    @property
    def mean(self) -> float:
        return math.fsum(self.values[:self.count]) / float(self.count) if self.count else float("nan")


def check_stop_running(
    iteration: int,
    start_time: float,
    rel_window: RelativeDecreaseWindow,
    params: AlgorithmParams,
    *,
    enable_window_stopping: bool = True,
) -> str | None:
    if time.perf_counter() >= effective_deadline(start_time, params):
        return "time_limit"
    if enable_window_stopping and getattr(params, "enable_window_stopping", True) and rel_window.count == rel_window.capacity and max(0., rel_window.mean) <= params.epsilon:
        return "window_decrease"
    if iteration >= params.max_iter:
        return "max_iter"
    return None


def failed_result(
    instance: SparseRecoveryInstance,
    x: np.ndarray,
    rows: list[dict[str, Any]],
    start_time: float,
    algorithm: str,
    stop_reason: str,
    message: str,
) -> AlgoResult:
    history = history_frame(rows)
    objective = float("nan")
    if len(history) and np.isfinite(history["objective"].iloc[-1]):
        objective = float(history["objective"].iloc[-1])
    return AlgoResult(
        x_final=x.copy(),
        objective_final=objective,
        status="failed",
        stop_reason=stop_reason,
        n_iter=max(0, len(history) - 1),
        runtime_sec=float(time.perf_counter() - start_time),
        history=history,
        extra={"algorithm": algorithm, "message": message},
    )


def finalize_result(
    instance: SparseRecoveryInstance,
    x: np.ndarray,
    rows: list[dict[str, Any]],
    start_time: float,
    algorithm: str,
    stop_reason: str,
    extra: dict[str, Any] | None = None,
) -> AlgoResult:
    presentation_started = time.perf_counter()
    history = history_frame(rows)
    objective = float(history["objective"].iloc[-1])
    merged_extra = {
        "algorithm": algorithm,
        "feasibility_box": feasibility_box_violation(x, instance.vartheta),
    }
    if extra:
        merged_extra.update(extra)
    merged_extra["presentation_seconds"] = time.perf_counter()-presentation_started
    return AlgoResult(
        x_final=x.copy(),
        objective_final=objective,
        status=stop_status_from_reason(stop_reason),
        stop_reason=stop_reason,
        n_iter=max(0, len(history) - 1),
        runtime_sec=float(time.perf_counter() - start_time),
        history=history,
        extra=merged_extra,
    )


def get_lipschitz(instance: SparseRecoveryInstance, params: AlgorithmParams) -> float:
    ## get \|G\|_2^2
    if params.lipschitz is not None:
        return max(float(params.lipschitz), 1e-12)
    return max(spectral_norm_squared(instance.G), 1e-12)
