"""Enhanced e-PSA for the finite-maximum top-k denominator.

The top-k absolute-value sum is represented exactly as the maximum of the
linear branches ``s.T @ x_I`` over all size-k supports and sign patterns.  This
module specializes Algorithm 6.1 of Boţ, Dao, and Li (MOR, 2022), using the
noninertial case from Remark 6.3.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from sparse_recovery.common import AlgoResult, AlgorithmParams, SparseRecoveryInstance, spectral_norm_squared
from sparse_recovery.model import DenominatorZeroError, denominator_g, grad_f, numerator_phi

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


class ActiveSetCapacityError(RuntimeError):
    """Raised instead of silently truncating the exact epsilon-active set."""


class ActiveScanTimeout(TimeoutError):
    """The exact active scan did not finish within the assigned budget."""


@dataclass(frozen=True)
class TopKLinearBranch:
    indices: np.ndarray
    signs: np.ndarray

    def gradient(self, n: int, gamma: float) -> np.ndarray:
        value = np.zeros(int(n), dtype=float)
        value[self.indices] = float(gamma) * self.signs
        return value

    def identifier(self) -> str:
        return ",".join(
            f"{int(index)}:{'+' if sign > 0 else '-'}"
            for index, sign in zip(self.indices, self.signs, strict=True)
        )


def epsilon_active_topk_branches(
    x: np.ndarray,
    k: int,
    gamma: float,
    epsilon_active: float,
    max_active_branches: int,
) -> list[TopKLinearBranch]:
    """Enumerate every epsilon-active linear branch, or fail explicitly.

    The search is exact.  A magnitude bound fixes coordinates that cannot be
    removed from an active support and prunes the remaining support tree.
    Sign-flipped branches are then enumerated under their exact value deficit.
    """

    x_arr = np.asarray(x, dtype=float).reshape(-1)
    n = x_arr.size
    k = min(max(int(k), 0), n)
    epsilon_active = float(epsilon_active)
    gamma = float(gamma)
    capacity = int(max_active_branches)
    if k <= 0 or gamma <= 0.0:
        raise ValueError("enhanced e-PSA requires k>0 and gamma>0.")
    if not np.isfinite(epsilon_active) or epsilon_active <= 0.0:
        raise ValueError("epsilon_active must be finite and strictly positive.")
    if capacity <= 0:
        raise ValueError("max_active_branches must be positive.")

    magnitudes = np.abs(x_arr)
    order = np.lexsort((np.arange(n), -magnitudes))
    top_sum = float(np.sum(magnitudes[order[:k]]))
    tolerance = epsilon_active / gamma
    cutoff = float(magnitudes[order[k - 1]])
    numerical = 32.0 * np.finfo(float).eps * max(1.0, top_sum, tolerance)

    fixed = [int(i) for i in order[:k] if magnitudes[i] - cutoff > tolerance + numerical]
    fixed_set = set(fixed)
    pool = [
        int(i)
        for i in order
        if int(i) not in fixed_set and magnitudes[i] >= cutoff - tolerance - numerical
    ]
    required = k - len(fixed)
    support_threshold = top_sum - tolerance - float(np.sum(magnitudes[fixed]))
    pool_values = np.asarray([magnitudes[i] for i in pool], dtype=float)
    prefix = np.r_[0.0, np.cumsum(pool_values)]
    branches: list[TopKLinearBranch] = []

    def add_sign_branches(support: list[int]) -> None:
        support_arr = np.asarray(sorted(support), dtype=int)
        support_value = float(np.sum(magnitudes[support_arr]))
        sign_budget = tolerance - (top_sum - support_value)
        base_signs = np.where(x_arr[support_arr] < 0.0, -1.0, 1.0)

        def signs_dfs(position: int, spent: float, signs: np.ndarray) -> None:
            if len(branches) >= capacity:
                raise ActiveSetCapacityError(
                    "Exact epsilon-active top-k branch count exceeds "
                    f"max_active_branches={capacity}."
                )
            if position == support_arr.size:
                branches.append(TopKLinearBranch(support_arr.copy(), signs.copy()))
                return
            signs_dfs(position + 1, spent, signs)
            flip_cost = 2.0 * magnitudes[support_arr[position]]
            if spent + flip_cost <= sign_budget + numerical:
                flipped = signs.copy()
                flipped[position] *= -1.0
                signs_dfs(position + 1, spent + flip_cost, flipped)

        signs_dfs(0, 0.0, base_signs)

    chosen: list[int] = []

    def supports_dfs(position: int, need: int, chosen_sum: float) -> None:
        if need == 0:
            if chosen_sum >= support_threshold - numerical:
                add_sign_branches(fixed + chosen)
            return
        if len(pool) - position < need:
            return
        best_possible = chosen_sum + float(prefix[position + need] - prefix[position])
        if best_possible < support_threshold - numerical:
            return
        chosen.append(pool[position])
        supports_dfs(position + 1, need - 1, chosen_sum + pool_values[position])
        chosen.pop()
        supports_dfs(position + 1, need, chosen_sum)

    supports_dfs(0, required, 0.0)
    if not branches:
        raise RuntimeError("The exact epsilon-active branch set is unexpectedly empty.")
    return branches


def iter_epsilon_active_topk_branches(
    x: np.ndarray,
    k: int,
    gamma: float,
    epsilon_active: float,
    *,
    deadline: float = float("inf"),
) -> Iterator[TopKLinearBranch]:
    """Stream the exact signed active set without capacity or recursion limits.

    The pruning bounds and preferred-sign traversal match the legacy list
    enumerator. Explicit stacks bound Python call depth independently of n
    and k. A timeout may interrupt screening, support search or sign search;
    callers must discard the entire partially completed scan.
    """
    def check_budget():
        if time.perf_counter() >= deadline:
            raise ActiveScanTimeout("Exact epsilon-active scan exceeded its budget")

    check_budget()
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    if not np.isfinite(x_arr).all():
        raise ValueError("x must contain only finite values")
    n = x_arr.size
    k = min(max(int(k), 0), n)
    gamma, epsilon_active = float(gamma), float(epsilon_active)
    if k <= 0 or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("enhanced e-PSA requires k>0 and finite gamma>0")
    if not np.isfinite(epsilon_active) or epsilon_active <= 0:
        raise ValueError("epsilon_active must be finite and strictly positive")
    magnitudes = np.abs(x_arr)
    order = np.lexsort((np.arange(n), -magnitudes))
    top_sum = float(np.sum(magnitudes[order[:k]]))
    tolerance = epsilon_active / gamma
    cutoff = float(magnitudes[order[k-1]])
    numerical = 32*np.finfo(float).eps*max(1., top_sum, tolerance)
    fixed = tuple(int(i) for i in order[:k] if magnitudes[i]-cutoff > tolerance+numerical)
    fixed_set = set(fixed)
    pool = tuple(int(i) for i in order if int(i) not in fixed_set and magnitudes[i] >= cutoff-tolerance-numerical)
    values = magnitudes[np.asarray(pool, dtype=int)]
    prefix = np.r_[0., np.cumsum(values)]
    threshold = top_sum-tolerance-float(np.sum(magnitudes[list(fixed)]))
    support_stack = [(0, k-len(fixed), 0., ())]
    while support_stack:
        check_budget()
        position, need, chosen_sum, chosen = support_stack.pop()
        if need == 0:
            if chosen_sum < threshold-numerical:
                continue
            support = np.asarray(sorted(fixed+chosen), dtype=int)
            budget = tolerance-(top_sum-float(np.sum(magnitudes[support])))
            preferred = np.where(x_arr[support] < 0., -1., 1.)
            sign_stack = [(0, 0., ())]
            while sign_stack:
                check_budget()
                sign_position, spent, flips = sign_stack.pop()
                if sign_position == len(support):
                    signs = preferred.copy()
                    if flips:
                        signs[np.asarray(flips, dtype=int)] *= -1.
                    yield TopKLinearBranch(support.copy(), signs)
                    continue
                cost = 2*float(magnitudes[support[sign_position]])
                # LIFO: preferred sign before the sign-flipped alternative.
                if spent+cost <= budget+numerical:
                    sign_stack.append((sign_position+1, spent+cost, flips+(sign_position,)))
                sign_stack.append((sign_position+1, spent, flips))
            continue
        if len(pool)-position < need:
            continue
        optimistic = chosen_sum+float(prefix[position+need]-prefix[position])
        if optimistic < threshold-numerical:
            continue
        support_stack.append((position+1, need, chosen_sum, chosen))
        support_stack.append((position+1, need-1, chosen_sum+float(values[position]), chosen+(pool[position],)))
    check_budget()


def _resolve_tau(specification: Any, lipschitz: float) -> tuple[float, str]:
    if specification is None or (
        isinstance(specification, str)
        and specification.strip().lower().replace("_", "") in {"1/lf", "inverse_lf", "inverself"}
    ):
        return 1.0 / lipschitz, "1/L_f"
    if isinstance(specification, str):
        raise ValueError("enhanced e-PSA tau must be positive or '1/L_f'.")
    tau = float(specification)
    if not np.isfinite(tau) or tau <= 0.0 or tau > 1.0 / lipschitz * (1.0 + 1e-12):
        raise ValueError("enhanced e-PSA requires 0 < tau <= 1/L_f.")
    return tau, "explicit"


def run_algorithm(
    instance: SparseRecoveryInstance,
    params: dict[str, Any] | AlgorithmParams | None = None,
    x0: np.ndarray | None = None,
    seed: int = 0,
) -> AlgoResult:
    p = params if isinstance(params, AlgorithmParams) else AlgorithmParams.from_mapping(params)
    raw = dict(params) if isinstance(params, dict) else {}
    lipschitz = max(float(spectral_norm_squared(instance.G)), 1e-12)
    tau, tau_source = _resolve_tau(raw.get("tau", 0.5), lipschitz)
    epsilon_active = float(raw.get("epsilon_active", 1e-8))
    max_active_branches = int(raw.get("max_active_branches", 4096))
    stream_active_branches = bool(raw.get("stream_active_branches", False))
    if float(raw.get("beta_weak", 0.0)) != 0.0:
        raise ValueError("top-k linear denominator branches require beta_weak=0.")
    if float(raw.get("mu_n", 0.0)) != 0.0 or float(raw.get("kappa_n", 0.0)) != 0.0:
        raise ValueError("This enhanced e-PSA specialization is noninertial: mu_n=kappa_n=0.")

    x = initial_x(instance, x0, seed)
    rows: list[dict[str, Any]] = []
    rel_window = RelativeDecreaseWindow(p.window_v)
    algorithm = "enhanced_epsa"
    start = time.perf_counter()
    deadline = effective_deadline(start, p)
    try:
        previous_objective, _, _ = append_history(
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
            tau=tau,
            epsilon_active=epsilon_active,
            active_branch_count=0,
            stream_active_branches=stream_active_branches,
        )
    except DenominatorZeroError as exc:
        return failed_result(instance, x, rows, start, algorithm, "denominator_zero", str(exc))

    stop_reason = "max_iter"
    total_candidate_subproblems = 0
    max_observed_active_branches = 0
    incomplete_scan_candidates = 0
    completed_scans = 0
    # In Algorithm 6.1, ell is the Lipschitz modulus of grad f^s.
    proximal_curvature = 1.0 / tau + lipschitz
    for iteration in range(1, p.max_iter + 1):
        if time.perf_counter() >= deadline:
            stop_reason = "time_limit"
            break
        old = x.copy()
        try:
            branches = (iter_epsilon_active_topk_branches(
                old, instance.k, instance.gamma, epsilon_active,
                deadline=deadline,
            ) if stream_active_branches else epsilon_active_topk_branches(
                old, instance.k, instance.gamma, epsilon_active, max_active_branches))
        except ActiveSetCapacityError as exc:
            return failed_result(instance, old, rows, start, algorithm, "active_set_capacity", str(exc))

        smooth_gradient = grad_f(old, instance.G, instance.y)
        candidates: list[np.ndarray] = []
        scores: list[float] = []
        best_candidate, best_branch, best_score, selected_position = None, None, float("inf"), -1
        active_count = 0
        try:
            for branch in branches:
                if time.perf_counter() >= deadline:
                    raise ActiveScanTimeout("Budget exhausted before candidate evaluation")
                branch_gradient = branch.gradient(instance.n, instance.gamma)
                center = old + (previous_objective * branch_gradient - smooth_gradient) / proximal_curvature
                candidate = prox_l1_box(center, instance.gamma/proximal_curvature, instance.vartheta)
                step = candidate-old
                score = float(numerator_phi(candidate, instance.G, instance.y, instance.gamma)
                              -previous_objective*denominator_g(candidate, instance.gamma, instance.k)
                              +.5/tau*float(step@step))
                if stream_active_branches:
                    total_candidate_subproblems += 1
                    if best_candidate is None or score < best_score:
                        best_candidate, best_branch, best_score, selected_position = candidate, branch, score, active_count
                else:
                    candidates.append(candidate)
                    scores.append(score)
                active_count += 1
                if time.perf_counter() >= deadline:
                    raise ActiveScanTimeout("Budget exhausted during candidate evaluation")
        except ActiveScanTimeout:
            incomplete_scan_candidates = active_count
            max_observed_active_branches = max(max_observed_active_branches, active_count)
            stop_reason = "time_limit"
            # An incomplete scan is not Algorithm 6.1's all-branch argmin.
            # Retain the last committed base, even if a good partial point exists.
            x = old
            break
        if active_count == 0:
            raise RuntimeError("Exact epsilon-active branch set unexpectedly empty")
        if stream_active_branches:
            x = best_candidate
            selected_identifier = best_branch.identifier()
            selected_score = best_score
        else:
            selected_position = int(np.argmin(np.asarray(scores)))
            x = candidates[selected_position]
            selected_identifier = branches[selected_position].identifier()
            selected_score = scores[selected_position]
            total_candidate_subproblems += active_count
        completed_scans += 1
        max_observed_active_branches = max(max_observed_active_branches, active_count)
        step_norm = float(np.linalg.norm(x - old))
        try:
            new_objective, _, _ = append_history(
                rows,
                iteration,
                start,
                instance,
                x,
                0.0,
                step_norm,
                "multi_branch_prox",
                p.denom_tol,
                lipschitz=lipschitz,
                tau=tau,
                epsilon_active=epsilon_active,
                active_branch_count=active_count,
                selected_candidate_position=selected_position,
                selected_branch=selected_identifier,
                selected_candidate_score=selected_score,
                total_candidate_subproblems=total_candidate_subproblems,
            )
        except DenominatorZeroError as exc:
            return failed_result(instance, old, rows, start, algorithm, "denominator_zero", str(exc))
        if time.perf_counter() >= deadline:
            rows.pop()
            x = old
            stop_reason = "time_limit"
            break

        relative_decrease = (previous_objective - new_objective) / max(1.0, previous_objective)
        rows[-1]["rel_decrease"] = float(relative_decrease)
        rel_window.append(float(relative_decrease))
        previous_objective = new_objective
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
            "tau": tau,
            "tau_source": tau_source,
            "epsilon_active": epsilon_active,
            "max_active_branches": max_active_branches,
            "total_candidate_subproblems": total_candidate_subproblems,
            "max_observed_active_branches": max_observed_active_branches,
            "active_set_enumeration": "exact_stream_without_capacity_limit" if stream_active_branches else "exact_or_explicit_failure",
            "stream_active_branches": stream_active_branches,
            "completed_scans": completed_scans,
            "incomplete_scan_candidates": incomplete_scan_candidates,
        },
    )
