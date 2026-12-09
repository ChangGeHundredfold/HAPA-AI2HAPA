from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np

from sparse_recovery.common import MatrixLike, matvec, soft_threshold
from sparse_recovery.model import (
    DenominatorZeroError,
    denominator_g,
    project_box,
    subgradient_topk_abs,
    topk_active_indices,
)


@dataclass
class HAPAParams:
    diagnostic_history: bool = True
    max_iter: int = 1000
    time_limit_sec: float = 100.0
    denom_tol: float = 1e-14
    epsilon: float = 1e-10
    window_v: int = 500
    enable_window_stopping: bool = True
    force_full_scan: bool = False
    stationarity_epsilon: float = 1e-10
    initial_stationarity_epsilon: float = 1e-4
    active_set_eta: float = 1e-8
    tolerance_decay: float = 2.0
    tau: float | None = None
    tau_factor: float | None = None
    tau_min: float = 1e-6
    tau_initial: float | None = None
    sigma_down: float = 1.0
    nu: float = 1.0
    inertial_parameter: float | None = None
    beta: float | None = None
    nonmonotone_window: int = 5
    wnf_descent: float = 1e-6
    line_search_shrink: float = 0.5
    line_search_sufficient_decrease: float = 1e-6
    max_line_search_trials: int = 50
    fail_on_line_search_failure: bool = True
    restart_on_line_search_failure: bool = True
    absolute_deadline: float | None = None

    @classmethod
    def from_mapping(cls, params: dict[str, Any] | None) -> "HAPAParams":
        if params is None:
            return cls()
        flattened = flatten_hapa_params(params)
        allowed = set(cls.__dataclass_fields__)
        filtered = {key: value for key, value in flattened.items() if key in allowed}
        obj = cls(**filtered)
        if obj.tolerance_decay <= 1.0:
            raise ValueError("tolerance_decay must be > 1")
        if obj.tau_factor is not None and obj.tau_factor <= 0.0:
            raise ValueError("tau_factor must be positive")
        if obj.tau is not None and obj.tau_factor is not None:
            raise ValueError("Specify at most one of tau and tau_factor")
        if obj.nu <= 0.0:
            raise ValueError("nu must be > 0")
        if obj.sigma_down <= 0.0:
            raise ValueError("sigma_down must be > 0")
        if obj.line_search_shrink <= 0.0 or obj.line_search_shrink >= 1.0:
            raise ValueError("line_search_shrink must be in (0,1)")
        return obj

    def resolved(self, lipschitz: float | None = None, algorithm: str = "hapa") -> dict[str, Any]:
        L = 1.0 if lipschitz is None else max(float(lipschitz), 1e-12)
        tau_lower_bound = max(L, float(self.tau_min))
        if self.tau_factor is not None:
            configured_tau = float(self.tau_factor) * L
            configured_tau_source = "factor_L_f"
        elif self.tau is not None:
            configured_tau = float(self.tau)
            configured_tau_source = "config"
        else:
            configured_tau = None
            configured_tau_source = None
        if algorithm in {"hapa", "hfdca"}:
            if configured_tau is None:
                tau = tau_lower_bound
                tau_source = "lipschitz_lower_bound" if L >= float(self.tau_min) else "tau_min_lower_bound"
            else:
                tau = max(configured_tau, tau_lower_bound)
                tau_source = (
                    configured_tau_source
                    if tau == configured_tau
                    else f"{configured_tau_source}_clamped_to_lipschitz_lower_bound"
                )
        else:
            tau = float(configured_tau if configured_tau is not None else tau_lower_bound)
            tau_source = (
                configured_tau_source
                if configured_tau is not None
                else "chosen_for_numerical_experiment_as_max(L_f,tau_min)"
            )
        tau_initial = float(self.tau_initial if self.tau_initial is not None else tau)
        beta = self.inertial_parameter if self.inertial_parameter is not None else self.beta
        beta_value = 0.5 if beta is None else float(beta)
        out = {
            "algorithm": algorithm,
            "max_iter": int(self.max_iter),
            "time_limit_sec": float(self.time_limit_sec),
            "denom_tol": float(self.denom_tol),
            "stopping_epsilon": float(self.epsilon),
            "window_v": int(self.window_v),
            "enable_window_stopping": bool(self.enable_window_stopping),
            "stationarity_epsilon": float(self.stationarity_epsilon),
            "initial_stationarity_epsilon": float(self.initial_stationarity_epsilon),
            "active_set_eta": float(self.active_set_eta),
            "tolerance_decay": float(self.tolerance_decay),
            "tau": tau,
            "tau_config": None if self.tau is None else float(self.tau),
            "tau_factor": None if self.tau_factor is None else float(self.tau_factor),
            "tau_lower_bound": tau_lower_bound,
            "tau_source": tau_source,
            "subproblem_solver_actual": "closed_form_tex_surrogate_prox",
        }
        if algorithm == "ni_hfdca_ls":
            out.update(
                {
                    "tau_min": float(self.tau_min),
                    "tau_initial": tau_initial,
                    "tau_initial_source": "config" if self.tau_initial is not None else "chosen_for_numerical_experiment_as_tau",
                    "sigma_down": float(self.sigma_down),
                    "nu": float(self.nu),
                    "inertial_parameter": beta_value,
                    "inertial_parameter_source": "config" if beta is not None else "chosen_for_numerical_experiment",
                    "nonmonotone_window": int(self.nonmonotone_window),
                    "wnf_descent": float(self.wnf_descent),
                    "line_search_shrink": float(self.line_search_shrink),
                    "line_search_sigma": float(1.0 / self.line_search_shrink),
                    "line_search_sufficient_decrease": float(self.line_search_sufficient_decrease),
                    "max_line_search_trials": int(self.max_line_search_trials),
                    "fail_on_line_search_failure": bool(self.fail_on_line_search_failure),
                    "restart_on_line_search_failure": bool(self.restart_on_line_search_failure),
                }
            )
        return out


@dataclass
class HAPAIterationState:
    epsilon_k: float
    tau_initial: float
    previous_x: np.ndarray


@dataclass
class SubproblemResult:
    x: np.ndarray
    objective: float
    status: str
    iterations: int
    residual: float
    initial_residual: float
    step_size: float
    residual_history: list[float] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DenominatorBranch:
    indices: tuple[int, ...]
    signs: tuple[float, ...]
    value: float
    index_array: np.ndarray | None = field(default=None, repr=False, compare=False)
    sign_array: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        index_array = (
            np.asarray(self.indices, dtype=int)
            if self.index_array is None
            else np.asarray(self.index_array, dtype=int).reshape(-1)
        )
        sign_array = (
            np.asarray(self.signs, dtype=float)
            if self.sign_array is None
            else np.asarray(self.sign_array, dtype=float).reshape(-1)
        )
        if index_array.size != sign_array.size:
            raise ValueError("indices and signs must have the same length")
        object.__setattr__(self, "index_array", index_array)
        object.__setattr__(self, "sign_array", sign_array)

    def gradient(self, n: int, gamma: float) -> np.ndarray:
        grad = np.zeros(int(n), dtype=float)
        if self.indices:
            grad[self.index_array] = float(gamma) * self.sign_array
        return grad


def flatten_hapa_params(params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    stopping = out.pop("stopping", None)
    if isinstance(stopping, dict):
        if "epsilon" in stopping and "epsilon" not in out:
            out["epsilon"] = stopping["epsilon"]
        if "window_v" in stopping and "window_v" not in out:
            out["window_v"] = stopping["window_v"]
    stationarity = out.pop("stationarity", None)
    if isinstance(stationarity, dict):
        if "epsilon" in stationarity:
            out.setdefault("stationarity_epsilon", stationarity["epsilon"])
        if "epsilon0" in stationarity:
            out.setdefault("initial_stationarity_epsilon", stationarity["epsilon0"])
        if "eta" in stationarity:
            out.setdefault("active_set_eta", stationarity["eta"])
        if "decay" in stationarity:
            out.setdefault("tolerance_decay", stationarity["decay"])
    line_search = out.pop("line_search", None)
    if isinstance(line_search, dict):
        if "shrink" in line_search:
            out.setdefault("line_search_shrink", line_search["shrink"])
        if "sufficient_decrease" in line_search:
            out.setdefault("line_search_sufficient_decrease", line_search["sufficient_decrease"])
        if "max_trials" in line_search:
            out.setdefault("max_line_search_trials", line_search["max_trials"])
        if "nonmonotone_window" in line_search:
            out.setdefault("nonmonotone_window", line_search["nonmonotone_window"])
        if "fail_on_failure" in line_search:
            out.setdefault("fail_on_line_search_failure", line_search["fail_on_failure"])
        if "restart_on_failure" in line_search:
            out.setdefault("restart_on_line_search_failure", line_search["restart_on_failure"])
    if "proximal_regularization" in out and out.get("tau") is None:
        out["tau"] = out["proximal_regularization"]
    return out


def hapa_prox_l1_box(u: np.ndarray, threshold: float, vartheta: float) -> np.ndarray:
    return project_box(soft_threshold(np.asarray(u, dtype=float), float(threshold)), vartheta)


def denominator_branch_subgradient(x: np.ndarray, gamma: float, k: int) -> np.ndarray:
    return float(gamma) * subgradient_topk_abs(x, k, tie_policy="deterministic")


def _branch_signs(x: np.ndarray, indices: np.ndarray) -> tuple[float, ...]:
    index_array = np.asarray(indices, dtype=int).reshape(-1)
    signs = np.sign(np.asarray(x, dtype=float)[index_array])
    signs[signs == 0.0] = 1.0
    return tuple(signs.tolist())


def _make_branch(x: np.ndarray, gamma: float, indices: tuple[int, ...] | np.ndarray) -> DenominatorBranch:
    ordered_array = np.sort(np.asarray(indices, dtype=int).reshape(-1))
    ordered = tuple(ordered_array.tolist())
    signs = _branch_signs(x, ordered_array)
    values = np.asarray(x, dtype=float)[ordered_array]
    value = float(gamma) * float(np.dot(np.asarray(signs, dtype=float), values)) if ordered else 0.0
    return DenominatorBranch(indices=ordered, signs=signs, value=value)


def denominator_branch_from_indices(
    x: np.ndarray,
    gamma: float,
    indices: tuple[int, ...] | np.ndarray,
    *,
    signs: tuple[float, ...] | np.ndarray | None = None,
    value: float | None = None,
    assume_sorted: bool = False,
) -> DenominatorBranch:
    """Build a preferred-sign denominator branch from cached active indices."""

    index_array = np.asarray(indices, dtype=int).reshape(-1)
    if not assume_sorted:
        index_array = np.sort(index_array)
    ordered = tuple(index_array.tolist())
    branch_signs = (
        _branch_signs(x, index_array)
        if signs is None
        else tuple(np.asarray(signs, dtype=float).reshape(-1).tolist())
    )
    if len(ordered) != len(branch_signs):
        raise ValueError("indices and signs must have the same length")
    if value is None:
        values = np.asarray(x, dtype=float)[index_array]
        value = (
            float(gamma) * float(np.dot(np.asarray(branch_signs, dtype=float), values))
            if ordered
            else 0.0
        )
    return DenominatorBranch(
        indices=ordered,
        signs=branch_signs,
        value=float(value),
        index_array=index_array,
        sign_array=np.asarray(branch_signs, dtype=float),
    )


def _make_signed_branch(
    x: np.ndarray,
    gamma: float,
    indices: tuple[int, ...],
    signs: tuple[float, ...],
) -> DenominatorBranch:
    raw_indices = tuple(int(i) for i in indices)
    raw_signs = tuple(float(s) for s in signs)
    if len(raw_indices) != len(raw_signs):
        raise ValueError("indices and signs must have the same length")
    ordered_pairs = sorted(zip(raw_indices, raw_signs))
    ordered = tuple(index for index, _ in ordered_pairs)
    branch_signs = tuple(sign for _, sign in ordered_pairs)
    values = np.asarray(x, dtype=float)[list(ordered)]
    value = float(gamma) * float(np.dot(np.asarray(branch_signs, dtype=float), values)) if ordered else 0.0
    return DenominatorBranch(indices=ordered, signs=branch_signs, value=value)


def denominator_active_branch(x: np.ndarray, gamma: float, k: int) -> DenominatorBranch:
    x = np.asarray(x, dtype=float).reshape(-1)
    n = x.size
    k_eff = max(0, min(int(k), n))
    if k_eff == 0:
        return DenominatorBranch(indices=(), signs=(), value=0.0)
    active = topk_active_indices(x, k_eff)
    return _make_branch(x, gamma, active)


def _iter_eta_active_support_positions(
    abs_sorted: np.ndarray,
    k: int,
    threshold: float,
    tolerance: float,
) -> Iterator[tuple[tuple[int, ...], float]]:
    """Yield every k-support whose preferred-sign value can reach threshold.

    The input values are nonincreasing. Before the output-sensitive search,
    coordinates that occur in every admissible support and coordinates that
    cannot occur in any admissible support are removed. If every remaining
    combination is admissible (in particular, on an exact-zero plateau), the
    combinations are generated directly rather than through Python DFS.
    """

    n = int(abs_sorted.size)
    if k == 0:
        yield (), 0.0
        return
    if k == n:
        yield tuple(range(n)), float(np.sum(abs_sorted))
        return

    best_sum = float(np.sum(abs_sorted[:k]))
    next_value = float(abs_sorted[k])
    cutoff_value = float(abs_sorted[k - 1])

    # A top-k position is mandatory when even its best replacement cannot
    # attain the enlarged-active-set threshold.
    mandatory = tuple(
        position
        for position in range(k)
        if best_sum - float(abs_sorted[position]) + next_value + tolerance < threshold
    )
    mandatory_set = set(mandatory)

    # An outside position is forbidden when the best support containing it
    # (the position plus the largest k-1 values) cannot attain the threshold.
    forbidden = {
        position
        for position in range(k, n)
        if best_sum - cutoff_value + float(abs_sorted[position]) + tolerance < threshold
    }
    candidates = tuple(
        position
        for position in range(n)
        if position not in mandatory_set and position not in forbidden
    )
    remaining = int(k - len(mandatory))
    if remaining < 0 or remaining > len(candidates):
        return

    mandatory_sum = float(np.sum(abs_sorted[list(mandatory)])) if mandatory else 0.0
    residual_threshold = float(threshold - mandatory_sum)
    if remaining == 0:
        if mandatory_sum + tolerance >= threshold:
            yield mandatory, mandatory_sum
        return

    candidate_values = np.asarray(abs_sorted[list(candidates)], dtype=float)
    largest_completion = float(np.sum(candidate_values[:remaining]))
    if largest_completion + tolerance < residual_threshold:
        return

    def emit(
        selected_local_positions: tuple[int, ...],
        selected_sum: float,
    ) -> tuple[tuple[int, ...], float]:
        # Mandatory positions form a prefix and forbidden positions form a
        # suffix of the sorted values, so this concatenation is already
        # increasing and needs no per-support sort.
        support = mandatory + tuple(candidates[position] for position in selected_local_positions)
        return support, float(mandatory_sum + selected_sum)

    # When even the smallest completion meets the threshold, screening is
    # complete and every remaining combination is admissible. This catches
    # the common sparse case in which all candidates lie on an exact-zero
    # plateau and avoids traversing a large Python recursion tree.
    smallest_completion = float(np.sum(candidate_values[-remaining:]))
    if smallest_completion + tolerance >= residual_threshold:
        constant_completion_sum = (
            float(remaining) * float(candidate_values[0])
            if float(candidate_values[0]) == float(candidate_values[-1])
            else None
        )
        for selected in combinations(range(len(candidates)), remaining):
            selected_sum = (
                constant_completion_sum
                if constant_completion_sum is not None
                else float(np.sum(candidate_values[list(selected)]))
            )
            yield emit(tuple(int(position) for position in selected), selected_sum)
        return

    prefix = np.concatenate(([0.0], np.cumsum(candidate_values, dtype=float)))
    chosen: list[int] = []

    def visit(start: int, remaining: int, current_sum: float) -> Iterator[tuple[tuple[int, ...], float]]:
        if remaining == 0:
            if current_sum + tolerance >= residual_threshold:
                yield emit(tuple(chosen), current_sum)
            return

        last_start = len(candidates) - remaining
        for position in range(start, last_start + 1):
            # With the current position fixed, the best completion takes the
            # next remaining-1 values because candidate_values is
            # nonincreasing.
            optimistic = current_sum + float(prefix[position + remaining] - prefix[position])
            if optimistic + tolerance < residual_threshold:
                break
            chosen.append(position)
            yield from visit(position + 1, remaining - 1, current_sum + float(candidate_values[position]))
            chosen.pop()

    yield from visit(0, remaining, 0.0)


def _iter_admissible_flip_sets(
    support_abs: np.ndarray,
    flip_budget: float,
    tolerance: float,
) -> Iterator[tuple[int, ...]]:
    """Yield sign flips whose loss, twice their absolute sum, fits the slack."""

    eligible = sorted(
        (float(weight), int(local_index))
        for local_index, weight in enumerate(np.asarray(support_abs, dtype=float))
        if float(weight) <= flip_budget + tolerance
    )
    chosen: list[int] = []

    def visit(start: int, current_sum: float) -> Iterator[tuple[int, ...]]:
        yield tuple(chosen)
        for position in range(start, len(eligible)):
            weight, local_index = eligible[position]
            next_sum = current_sum + weight
            if next_sum > flip_budget + tolerance:
                break
            chosen.append(local_index)
            yield from visit(position + 1, next_sum)
            chosen.pop()

    yield from visit(0, 0.0)


def iter_denominator_eta_active_branches(
    x: np.ndarray,
    gamma: float,
    k: int,
    eta: float,
) -> Iterator[DenominatorBranch]:
    """Yield the complete signed finite-max set J_eta(x).

    The enumeration is output-sensitive. A branch-and-bound traversal first
    prunes supports whose best possible signed value is below the threshold;
    for each surviving support it enumerates only sign flips affordable by
    that support's remaining eta slack.
    """

    x = np.asarray(x, dtype=float).reshape(-1)
    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain only finite values")
    gamma = float(gamma)
    eta = float(eta)
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("gamma must be finite and positive")
    if not np.isfinite(eta) or eta < 0.0:
        raise ValueError("eta must be finite and nonnegative")

    n = x.size
    k_eff = max(0, min(int(k), n))
    if k_eff == 0:
        yield DenominatorBranch(indices=(), signs=(), value=0.0)
        return

    abs_x = np.abs(x)
    order = np.lexsort((np.arange(n), -abs_x))
    abs_sorted = abs_x[order]
    best_abs_sum = float(np.sum(abs_sorted[:k_eff]))
    g_value = gamma * best_abs_sum
    value_threshold = g_value - eta
    value_tolerance = 64.0 * np.finfo(float).eps * max(1.0, abs(g_value), abs(value_threshold))
    abs_tolerance = value_tolerance / gamma
    support_threshold = best_abs_sum - eta / gamma

    for support_positions, support_abs_sum in _iter_eta_active_support_positions(
        abs_sorted,
        k_eff,
        support_threshold,
        abs_tolerance,
    ):
        indices = tuple(sorted(int(order[position]) for position in support_positions))
        support_abs = abs_x[list(indices)]
        preferred_signs = list(_branch_signs(x, indices))
        flip_budget = 0.5 * max(0.0, support_abs_sum - support_threshold + abs_tolerance)

        for flipped_local_indices in _iter_admissible_flip_sets(support_abs, flip_budget, abs_tolerance):
            signs = preferred_signs.copy()
            for local_index in flipped_local_indices:
                signs[local_index] = -signs[local_index]
            branch = _make_signed_branch(x, gamma, indices, tuple(signs))
            if branch.value + value_tolerance >= value_threshold:
                yield branch


def denominator_eta_active_branches(
    x: np.ndarray,
    gamma: float,
    k: int,
    eta: float,
) -> list[DenominatorBranch]:
    """Return the complete signed finite-max set J_eta(x) as a list."""

    return list(iter_denominator_eta_active_branches(x, gamma, k, eta))


def ensure_positive_denominator(x: np.ndarray, gamma: float, k: int, denom_tol: float) -> float:
    denom = denominator_g(x, gamma, k)
    if denom <= denom_tol:
        raise DenominatorZeroError(
            f"denominator gamma*topk_abs_sum(x,k)={denom:.3e} is <= denom_tol={denom_tol:.3e}"
        )
    return float(denom)


def deterministic_positive_initial_x(
    n: int,
    k: int,
    vartheta: float,
    seed: int = 0,
    nonzero_fraction: float = 0.1,
    scale: float = 1.0,
) -> np.ndarray:
    n = int(n)
    support_size = max(1, min(n, int(np.ceil(float(nonzero_fraction) * n)), max(1, int(k))))
    rng = np.random.default_rng(int(seed))
    support = rng.permutation(n)[:support_size]
    magnitude = float(scale)
    if np.isfinite(vartheta):
        magnitude = min(magnitude, 0.5 * float(vartheta))
    magnitude = max(magnitude, 1e-6)
    x = np.zeros(n, dtype=float)
    signs = np.where(np.arange(support_size) % 2 == 0, 1.0, -1.0)
    x[support] = magnitude * signs
    return project_box(x, vartheta)


def least_squares_value(G: MatrixLike, y: np.ndarray, x: np.ndarray) -> float:
    residual = matvec(G, np.asarray(x, dtype=float).reshape(-1)) - np.asarray(y, dtype=float).reshape(-1)
    return 0.5 * float(residual @ residual)


def hapa_surrogate_objective(
    x: np.ndarray,
    base: np.ndarray,
    linear_term: np.ndarray,
    gamma: float,
    tau: float,
    vartheta: float,
) -> float:
    x = np.asarray(x, dtype=float).reshape(-1)
    if not np.isinf(vartheta) and np.max(np.abs(x), initial=0.0) > float(vartheta) + 1e-10:
        return float("inf")
    base = np.asarray(base, dtype=float).reshape(-1)
    linear_term = np.asarray(linear_term, dtype=float).reshape(-1)
    diff = x - base
    return (
        float(gamma) * float(np.linalg.norm(x, 1))
        + 0.5 * float(tau) * float(diff @ diff)
        + float(linear_term @ x)
    )


def _prox_gradient_residual(
    x: np.ndarray,
    grad: np.ndarray,
    gamma: float,
    vartheta: float,
    lipschitz: float,
) -> float:
    prox = hapa_prox_l1_box(x - grad / lipschitz, gamma / lipschitz, vartheta)
    return float(lipschitz * np.linalg.norm(x - prox))


def solve_hapa_surrogate_subproblem(
    base: np.ndarray,
    linear_term: np.ndarray,
    gamma: float,
    tau: float,
    vartheta: float,
) -> SubproblemResult:
    tau = max(float(tau), 1e-15)
    base = np.asarray(base, dtype=float).reshape(-1)
    linear_term = np.asarray(linear_term, dtype=float).reshape(-1)
    x = hapa_prox_l1_box(base - linear_term / tau, gamma / tau, vartheta)
    # The subproblem is solved by this single closed-form proximal map. Its
    # initial proximal residual is tau*||base-x||, and the terminal residual
    # is exactly zero by the proximal optimality condition; recomputing either
    # with extra full-vector proximal maps would be redundant.
    initial_residual = float(tau * np.linalg.norm(base - x))
    residual = 0.0
    return SubproblemResult(
        x=x,
        objective=hapa_surrogate_objective(x, base, linear_term, gamma, tau, vartheta),
        status="converged",
        iterations=1,
        residual=residual,
        initial_residual=initial_residual,
        step_size=1.0 / tau,
        residual_history=[initial_residual, residual],
    )


# Backward-compatible names for historical configs, tests, and result tooling.
HFDCAParams = HAPAParams
HFDCAIterationState = HAPAIterationState
flatten_hfdca_params = flatten_hapa_params
hfdca_prox_l1_box = hapa_prox_l1_box
hfdca_surrogate_objective = hapa_surrogate_objective
solve_hfdca_surrogate_subproblem = solve_hapa_surrogate_subproblem
