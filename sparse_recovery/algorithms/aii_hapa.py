from __future__ import annotations

"""Exact sparse-recovery specialization of manuscript AII-HAPA.

The denominator components are linear, hence convex with weak-convexity
modulus rho_g=0. Every inertial indexwise surrogate has the box-clipped
soft-thresholding solution stated in the manuscript, so its actual inner error
is zero. A configured positive c still enters the manuscript's conservative
omega bound. The outer algorithm executes the complete adaptive
curvature, safeguarded-inertia, exact Phase-II, omega, and tolerance-reduction
logic of AII-HAPA.
"""

from dataclasses import dataclass, replace
import time
import math
from typing import Any

import numpy as np

from sparse_recovery.common import (
    AlgoResult,
    AlgorithmParams,
    SparseRecoveryInstance,
    matvec,
    spectral_norm_squared,
)
from sparse_recovery.model import DenominatorZeroError

from ._base import RelativeDecreaseWindow, check_stop_running, effective_deadline, failed_result, finalize_result
from .hapa import (
    PointState,
    _append_cached_history,
    _cached_transpose,
    _candidate_descent_from_state,
    _evaluate_point,
    _nan_history_fields,
    _positive_initial_x,
)
from .hfdca_common import (
    DenominatorBranch,
    SubproblemResult,
    denominator_branch_from_indices,
    hapa_prox_l1_box,
    iter_denominator_eta_active_branches,
)


@dataclass(frozen=True)
class AIIHAPAParams:
    diagnostic_history: bool = True
    known_lipschitz_f: float | None = None
    max_iter: int = 1000
    time_limit_sec: float = 100.0
    denom_tol: float = 1e-14
    epsilon: float = 1e-10
    window_v: int = 500
    enable_window_stopping: bool = True
    force_full_scan: bool = False
    stationarity_epsilon: float = 1e-8
    initial_stationarity_epsilon: float = 1e-4
    active_set_eta: float = 1e-8
    tolerance_decay: float = 2.0
    tau_min: float | None = None
    tau_min_factor: float | None = None
    tau_min_source: str = "auto"
    gamma_tau: float = 2.0
    beta_bar: float = 0.995
    sigma: float = 0.0
    max_curvature_trials: int = 50
    max_beta_reductions: int = 50
    c: float = 0.0
    oracle_journal_path: str | None = None
    oracle_journal_chunk_size: int = 64
    absolute_deadline: float | None = None

    @classmethod
    def from_mapping(cls, params: dict[str, Any] | AlgorithmParams | None) -> "AIIHAPAParams":
        if isinstance(params, AlgorithmParams):
            raw: dict[str, Any] = vars(params)
        else:
            raw = {} if params is None else dict(params)

        flat = dict(raw)
        stopping = flat.pop("stopping", None)
        if isinstance(stopping, dict):
            flat.setdefault("epsilon", stopping.get("epsilon"))
            flat.setdefault("window_v", stopping.get("window_v"))

        stationarity = flat.pop("stationarity", None)
        if isinstance(stationarity, dict):
            flat.setdefault("stationarity_epsilon", stationarity.get("epsilon"))
            flat.setdefault("initial_stationarity_epsilon", stationarity.get("epsilon0"))
            flat.setdefault("active_set_eta", stationarity.get("eta"))
            flat.setdefault("tolerance_decay", stationarity.get("decay"))

        curvature = flat.pop("curvature_search", None)
        if isinstance(curvature, dict):
            flat.setdefault("max_curvature_trials", curvature.get("max_trials"))
            flat.setdefault("max_beta_reductions", curvature.get("max_beta_reductions"))

        # Compatibility aliases make migration from the historical
        # ni_hfdca_ls configuration explicit without reusing its algorithm.
        if "beta_bar" not in flat and flat.get("inertial_parameter") is not None:
            flat["beta_bar"] = flat["inertial_parameter"]
        line_search = flat.pop("line_search", None)
        if isinstance(line_search, dict):
            shrink = line_search.get("shrink")
            if "gamma_tau" not in flat and shrink is not None:
                flat["gamma_tau"] = 1.0 / float(shrink)
            flat.setdefault("max_curvature_trials", line_search.get("max_trials"))

        tau_min = flat.get("tau_min")
        if isinstance(tau_min, str):
            if tau_min.strip().lower().replace("_", "") not in {"lf", "lipschitz"}:
                raise ValueError("AII-HAPA tau_min string value must be 'L_f'")
            flat["tau_min"] = None
            flat["tau_min_source"] = "L_f"
        elif tau_min is not None:
            flat.setdefault("tau_min_source", "explicit")

        allowed = set(cls.__dataclass_fields__)
        filtered = {key: value for key, value in flat.items() if key in allowed and value is not None}
        obj = cls(**filtered)
        obj._validate()
        return obj

    def _validate(self) -> None:
        if not np.isfinite(self.c) or self.c < 0.0:
            raise ValueError("AII-HAPA requires finite c >= 0")
        if self.oracle_journal_chunk_size <= 0:
            raise ValueError("oracle_journal_chunk_size must be positive")
        if not (0.0 < self.stationarity_epsilon < self.initial_stationarity_epsilon):
            raise ValueError("AII-HAPA requires 0 < stationarity_epsilon < initial_stationarity_epsilon")
        if self.active_set_eta <= 0.0:
            raise ValueError("AII-HAPA requires active_set_eta > 0")
        if self.tau_min is not None and self.tau_min <= 0.0:
            raise ValueError("AII-HAPA requires tau_min > 0")
        if self.tau_min_factor is not None and self.tau_min_factor <= 0.0:
            raise ValueError("AII-HAPA requires tau_min_factor > 0")
        if self.tau_min is not None and self.tau_min_factor is not None:
            raise ValueError("Specify at most one of tau_min and tau_min_factor")
        if self.tau_min_source not in {"auto", "L_f", "factor_L_f", "explicit"}:
            raise ValueError("AII-HAPA tau_min_source must be auto, L_f, factor_L_f, or explicit")
        if self.gamma_tau <= 1.0:
            raise ValueError("AII-HAPA requires gamma_tau > 1")
        if not (0.0 <= self.beta_bar < 1.0):
            raise ValueError("AII-HAPA requires beta_bar in [0,1)")
        if self.sigma != 0.0:
            raise ValueError("Current manuscript AII-HAPA requires sigma=0 (fixed tau_min weight)")
        if self.tolerance_decay <= 1.0:
            raise ValueError("AII-HAPA requires tolerance_decay > 1")
        if self.max_curvature_trials <= 0:
            raise ValueError("max_curvature_trials must be positive")
        if self.max_beta_reductions < 0:
            raise ValueError("max_beta_reductions must be nonnegative")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if self.time_limit_sec <= 0.0:
            raise ValueError("time_limit_sec must be positive")
        if self.window_v <= 0:
            raise ValueError("window_v must be positive")

    def resolved(self) -> dict[str, Any]:
        if self.tau_min is None:
            raise RuntimeError("AII-HAPA tau_min must be resolved against the instance before use")
        return {
            "algorithm": "aii_hapa",
            "max_iter": int(self.max_iter),
            "time_limit_sec": float(self.time_limit_sec),
            "denom_tol": float(self.denom_tol),
            "stopping_epsilon": float(self.epsilon),
            "window_v": int(self.window_v),
            "enable_window_stopping": bool(self.enable_window_stopping),
            "force_full_scan": bool(self.force_full_scan),
            "epsilon": float(self.stationarity_epsilon),
            "epsilon0": float(self.initial_stationarity_epsilon),
            "eta": float(self.active_set_eta),
            "gamma_epsilon": float(self.tolerance_decay),
            "tau_min": float(self.tau_min),
            "acceptance_weight": float(self.tau_min),
            "tau_min_factor": None if self.tau_min_factor is None else float(self.tau_min_factor),
            "tau_min_source": str(self.tau_min_source),
            "gamma_tau": float(self.gamma_tau),
            "beta_bar": float(self.beta_bar),
            "sigma": float(self.sigma),
            "rho_g": 0.0,
            "max_curvature_trials": int(self.max_curvature_trials),
            "max_beta_reductions": int(self.max_beta_reductions),
            "subproblem_solver_actual": "exact_box_clipped_soft_threshold",
            "inner_error": 0.0,
            "c": float(self.c),
            "oracle_journal_path": self.oracle_journal_path,
            "oracle_journal_chunk_size": int(self.oracle_journal_chunk_size),
        }


@dataclass(frozen=True)
class AdmissibleTrial:
    branch: DenominatorBranch
    tau: float
    state: PointState
    subproblem: SubproblemResult
    delta: float
    p_value: float
    q_noninertial: float
    q_inertial: float
    curvature_trials: int


@dataclass(frozen=True)
class TrialSearchResult:
    trial: AdmissibleTrial | None
    trials: int
    stop_reason: str | None
    message: str


class _PrimaryBranchView:
    """Use cached arrays; materialize branch identities only on a full scan."""
    __slots__ = ('index_array','sign_array','value')

    def __init__(self,state):
        self.index_array,self.sign_array,self.value=state.active_indices,state.active_signs,state.denominator

    @property
    def indices(self):return tuple(self.index_array.tolist())

    @property
    def signs(self):return tuple(self.sign_array.tolist())


class _LazyTrial:
    """Model scores are needed only when a pass compares multiple branches.

    For the quadratic numerator and affine denominator components, tau >= L_f
    implies P(y) <= Q(y). This uses the same supplied L_f as HAPA. The generic
    numerical backtracking path remains available when that premise is absent.
    """
    def __init__(self,instance,base,gradient,theta,branch,tau,beta,v,state):
        self.branch,self.tau,self.state=branch,tau,state
        self.p_value=state.numerator-theta*state.denominator
        self.delta=-self.p_value
        self.curvature_trials,self.subproblem=1,None
        self._q=None
        self._arguments=instance,base,gradient,theta,beta,v

    @property
    def q_noninertial(self):
        if self._q is None:
            instance,base,gradient,theta,beta,v=self._arguments
            d=self.state.x-base.x
            gyj=self.branch.value+instance.gamma*float(self.branch.sign_array@d[self.branch.index_array])
            fbase=base.least_squares if math.isfinite(base.least_squares) else .5*float(base.residual@base.residual)
            self._q=fbase+float(gradient@d)+.5*self.tau*float(d@d)+self.state.regularization-theta*gyj
        return self._q

    @property
    def q_inertial(self):
        instance,base,gradient,theta,beta,v=self._arguments
        return self.q_noninertial-self.tau*beta*float(v@(self.state.x-base.x))


def _comparison_tolerance(lhs: float, rhs: float) -> float:
    return 1.4210854715202004e-14 * max(1.0, abs(float(lhs)), abs(float(rhs)))


def _less_equal_numerically(lhs: float, rhs: float) -> bool:
    # Infinity is an invalid numerical trial or the explicit domain-rejection
    # sentinel. Never accept nonfinite values via an infinite error margin.
    if not (math.isfinite(lhs) and math.isfinite(rhs)):
        return False
    return float(lhs) <= float(rhs) + _comparison_tolerance(lhs, rhs)


def _stationarity_gap_satisfied(gap: float, tolerance: float) -> bool:
    """Apply the requested theoretical-return tolerance without model slack."""

    return float(gap) <= float(tolerance)


def _exact_inertial_subproblem(
    instance: SparseRecoveryInstance,
    base_state: PointState,
    grad_base: np.ndarray,
    theta: float,
    branch: DenominatorBranch,
    tau: float,
    beta: float,
    v: np.ndarray,
    *,
    diagnostic: bool = True,
) -> tuple[np.ndarray, float, float, SubproblemResult]:
    linear_term = np.asarray(grad_base, dtype=float).copy()
    xi_dot_diff_indices = branch.index_array
    if branch.index_array.size:
        linear_term[xi_dot_diff_indices] -= (
            float(theta)
            * float(instance.gamma)
            * branch.sign_array
        )
    center = base_state.x + float(beta) * np.asarray(v, dtype=float)
    y = hapa_prox_l1_box(
        center - linear_term / float(tau),
        instance.gamma / float(tau),
        instance.vartheta,
    )
    diff = y - base_state.x
    f_base = base_state.least_squares if math.isfinite(base_state.least_squares) else 0.5 * float(base_state.residual @ base_state.residual)
    g_j_y = float(branch.value)
    if branch.index_array.size:
        g_j_y += float(instance.gamma) * float(
            branch.sign_array @ diff[xi_dot_diff_indices]
        )
    regularization_y = float(instance.gamma) * float(np.sum(np.abs(y)))
    q_noninertial = (
        f_base
        + float(grad_base @ diff)
        + 0.5 * float(tau) * float(diff @ diff)
        + regularization_y
        - float(theta) * g_j_y
    )
    q_inertial = q_noninertial - float(tau) * float(beta) * float(np.asarray(v, dtype=float) @ diff)
    subproblem = SubproblemResult(
        x=y,
        objective=float(q_inertial),
        status="exact",
        iterations=1,
        residual=0.0,
        initial_residual=float("nan"),
        step_size=1.0 / float(tau),
        residual_history=[0.0],
        extra={
            "branch_indices": branch.indices if diagnostic else None,
            "branch_signs": branch.signs if diagnostic else None,
            "branch_value": float(branch.value),
            "q_noninertial": float(q_noninertial),
            "q_inertial": float(q_inertial),
            "inner_error_norm": 0.0,
            "regularization_y": regularization_y,
        },
    )
    return y, float(q_noninertial), float(q_inertial), subproblem


def _quiet_numerical_trial(
    instance, base_state, grad_base, theta, branch, beta, v, params, deadline,
):
    """Same numerical majorization test, without unused diagnostic objects.

    This path is needed when tau_min is below L_f. It explicitly tests P<=Q
    on every trial and never substitutes the global Lipschitz sufficient test.
    """
    tau = float(params.tau_min)
    linear = np.asarray(grad_base, dtype=float).copy()
    if branch.index_array.size:
        linear[branch.index_array] -= float(theta)*float(instance.gamma)*branch.sign_array
    center = base_state.x + float(beta)*np.asarray(v,dtype=float)
    f_base = base_state.least_squares if math.isfinite(base_state.least_squares) else .5*float(base_state.residual@base_state.residual)
    last_message = 'curvature search did not start'
    for trial_number in range(1,int(params.max_curvature_trials)+1):
        if time.perf_counter() >= deadline:
            return TrialSearchResult(None,trial_number-1,'time_limit','time limit during curvature search')
        y = hapa_prox_l1_box(center-linear/tau,instance.gamma/tau,instance.vartheta)
        diff = y-base_state.x
        g_j_y = float(branch.value)
        if branch.index_array.size:
            g_j_y += float(instance.gamma)*float(branch.sign_array@diff[branch.index_array])
        regularization = float(instance.gamma)*float(np.sum(np.abs(y)))
        q = f_base+float(grad_base@diff)+.5*tau*float(diff@diff)+regularization-float(theta)*g_j_y
        state = _evaluate_point(instance,y,params.denom_tol,require_positive_denominator=False,regularization=regularization)
        p_value = float(state.numerator)-float(theta)*float(state.denominator)
        if _less_equal_numerically(p_value,q):
            trial = _LazyTrial(instance,base_state,grad_base,theta,branch,tau,beta,v,state)
            trial._q = float(q)
            trial.curvature_trials = trial_number
            return TrialSearchResult(trial,trial_number,None,'accepted numerical quadratic majorization')
        last_message = f'majorization failed: P={p_value:.6e} > Q={q:.6e} at tau={tau:.6e}'
        tau *= float(params.gamma_tau)
    return TrialSearchResult(None,int(params.max_curvature_trials),'curvature_search_failed',last_message)


def _compute_admissible_trial(
    instance: SparseRecoveryInstance,
    base_state: PointState,
    grad_base: np.ndarray,
    theta: float,
    branch: DenominatorBranch,
    beta: float,
    v: np.ndarray,
    params: AIIHAPAParams,
    deadline: float,
    *,
    journal=None,
    journal_context: dict[str, Any] | None = None,
) -> TrialSearchResult:
    tau = float(params.tau_min)
    if (not params.diagnostic_history and journal is None and params.known_lipschitz_f is not None
            and math.isfinite(params.known_lipschitz_f) and params.known_lipschitz_f>0
            and tau >= 1.0000001*params.known_lipschitz_f):
        if time.perf_counter()>=deadline:
            return TrialSearchResult(None,0,'time_limit','time limit before exact prox')
        linear=grad_base.copy()
        linear[branch.index_array]-=theta*instance.gamma*branch.sign_array
        center=base_state.x if beta==0 else base_state.x+beta*v
        y=hapa_prox_l1_box(center-linear/tau,instance.gamma/tau,instance.vartheta)
        state=_evaluate_point(instance,y,params.denom_tol,require_positive_denominator=False)
        trial=_LazyTrial(instance,base_state,grad_base,theta,branch,tau,beta,v,state)
        return TrialSearchResult(trial,1,None,'analytic quadratic majorization')
    if not params.diagnostic_history and journal is None:
        return _quiet_numerical_trial(instance,base_state,grad_base,theta,branch,beta,v,params,deadline)
    last_message = "curvature search did not start"

    for trial_number in range(1, int(params.max_curvature_trials) + 1):
        if time.perf_counter() >= deadline:
            return TrialSearchResult(None, trial_number - 1, "time_limit", "time limit during curvature search")

        y, q_noninertial, q_inertial, subproblem = _exact_inertial_subproblem(
            instance,
            base_state,
            grad_base,
            theta,
            branch,
            tau,
            beta,
            v,
            diagnostic=params.diagnostic_history or journal is not None,
        )
        residual = matvec(instance.G, y) - instance.y
        try:
            state = _evaluate_point(
                instance, y, params.denom_tol, residual=residual,
                require_positive_denominator=False,
                regularization=subproblem.extra["regularization_y"],
            )
        except DenominatorZeroError as exc:
            return TrialSearchResult(
                None,
                trial_number,
                "denominator_zero",
                f"closed-form trial is outside the positive fractional domain: {exc}",
            )

        p_value = float(state.numerator) - float(theta) * float(state.denominator)
        majorization_accepted = _less_equal_numerically(p_value, q_noninertial)
        if journal is not None:
            candidate_id = journal.candidate(
                x=base_state.x, v=v, y=y, grad=grad_base,
                indices=branch.index_array, signs=branch.sign_array,
                **(journal_context or {}),
                curvature_trial=trial_number, tau=float(tau), beta=float(beta),
                theta=float(theta), branch_value=float(branch.value),
                q_noninertial=float(q_noninertial), q_inertial=float(q_inertial),
                p_value=float(p_value), majorization_accepted=bool(majorization_accepted),
            )
            subproblem.extra["journal_candidate_id"] = candidate_id
        if majorization_accepted:
            return TrialSearchResult(
                AdmissibleTrial(
                    branch=branch,
                    tau=float(tau),
                    state=state,
                    subproblem=subproblem,
                    delta=-float(p_value),
                    p_value=float(p_value),
                    q_noninertial=float(q_noninertial),
                    q_inertial=float(q_inertial),
                    curvature_trials=trial_number,
                ),
                trial_number,
                None,
                "accepted",
            )

        last_message = (
            f"majorization failed: P={p_value:.6e} > Q={q_noninertial:.6e} "
            f"at tau={tau:.6e}"
        )
        tau *= float(params.gamma_tau)

    return TrialSearchResult(
        None,
        int(params.max_curvature_trials),
        "curvature_search_failed",
        last_message,
    )


def _kappa(state: PointState, params: AIIHAPAParams) -> float:
    return float(params.tau_min) / float(state.denominator)


def _acceptance_functional(
    base_state: PointState,
    candidate_state: PointState,
    w: np.ndarray,
    beta: float,
    v: np.ndarray,
    params: AIIHAPAParams,
) -> float:
    if not np.isfinite(candidate_state.objective) or candidate_state.denominator <= params.denom_tol:
        return float("inf")
    return (
        float(candidate_state.objective)
        + _kappa(candidate_state, params) * float(np.asarray(w, dtype=float) @ np.asarray(w, dtype=float))
        - float(base_state.objective)
        - float(beta) * _kappa(base_state, params) * float(np.asarray(v, dtype=float) @ np.asarray(v, dtype=float))
    )


def _phase_ii_omega(trials: list[AdmissibleTrial], beta: float, v: np.ndarray,
                    c: float = 0.0, epsilon_k: float = 0.0) -> float:
    """Use the manuscript's guaranteed c*epsilon_k, even for an exact prox."""

    v_norm_sq = float(np.asarray(v, dtype=float) @ np.asarray(v, dtype=float))
    if c == 0.0:  # Preserve the historical exact specialization bit for bit.
        return max(0.5 * float(trial.tau) * float(beta) ** 2 * v_norm_sq for trial in trials)
    return max((np.sqrt(c*epsilon_k) + np.sqrt(float(trial.tau)/2.0)
                * float(beta) * np.sqrt(v_norm_sq))**2 for trial in trials)


def _nan_aii_history_fields() -> dict[str, Any]:
    fields = _nan_history_fields()
    fields.update(
        {
            "epsilon_k_before": np.nan,
            "epsilon_k_after": np.nan,
            "beta_reductions": 0,
            "v_norm_before": np.nan,
            "v_norm_after": np.nan,
            "m_k": np.nan,
            "lyapunov_value": np.nan,
            "curvature_trials": 0,
            "curvature_backtracks": 0,
            "surrogate_solves": 0,
            "inner_error_norm": np.nan,
            "omega_k": np.nan,
            "tau_hat": np.nan,
            "phase_ii_entries": 0,
            "eta_active_set_size": np.nan,
            "eta_active_set_size_lower_bound": 0,
            "eta_active_set_enumeration_complete": False,
            "phase_ii_surrogate_solves": 0,
            "theoretical_return": False,
        }
    )
    return fields


def _result_extra(
    params: AIIHAPAParams,
    total_surrogate_solves: int,
    total_curvature_backtracks: int,
    total_beta_reductions: int,
    total_phase_ii_entries: int,
    total_phase_ii_surrogate_solves: int,
    max_complete_eta_active_set_size: int,
    max_eta_active_set_size_lower_bound: int,
    completed_eta_active_set_enumerations: int,
    complete_eta_active_set_size_sum: int,
    incomplete_eta_active_set_enumerations: int,
    incomplete_eta_active_set_size_lower_bound_sum: int,
    max_incomplete_eta_active_set_size_lower_bound: int,
) -> dict[str, Any]:
    return {
        "resolved_hyperparameters": params.resolved(),
        "screening_policy": "exact_eta_active_branches",
        "inner_solver": "exact_box_clipped_soft_threshold",
        "rho_g": 0.0,
        "total_surrogate_solves": int(total_surrogate_solves),
        "total_curvature_backtracks": int(total_curvature_backtracks),
        "total_beta_reductions": int(total_beta_reductions),
        "total_phase_ii_entries": int(total_phase_ii_entries),
        "total_phase_ii_surrogate_solves": int(total_phase_ii_surrogate_solves),
        # Retain the historical key as an exact-size compatibility alias. It
        # is positive only when an eta-active enumeration reaches exhaustion.
        "max_eta_active_set_size": int(max_complete_eta_active_set_size),
        "max_complete_eta_active_set_size": int(max_complete_eta_active_set_size),
        "max_eta_active_set_size_lower_bound": int(max_eta_active_set_size_lower_bound),
        "completed_eta_active_set_enumerations": int(completed_eta_active_set_enumerations),
        "complete_eta_active_set_size_sum": int(complete_eta_active_set_size_sum),
        "mean_complete_eta_active_set_size": (
            float(complete_eta_active_set_size_sum) / float(completed_eta_active_set_enumerations)
            if completed_eta_active_set_enumerations
            else None
        ),
        "incomplete_eta_active_set_enumerations": int(incomplete_eta_active_set_enumerations),
        "incomplete_eta_active_set_size_lower_bound_sum": int(
            incomplete_eta_active_set_size_lower_bound_sum
        ),
        "mean_incomplete_eta_active_set_size_lower_bound": (
            float(incomplete_eta_active_set_size_lower_bound_sum)
            / float(incomplete_eta_active_set_enumerations)
            if incomplete_eta_active_set_enumerations
            else None
        ),
        "max_incomplete_eta_active_set_size_lower_bound": int(
            max_incomplete_eta_active_set_size_lower_bound
        ),
    }


def run_algorithm(
    instance: SparseRecoveryInstance,
    params: dict[str, Any] | AlgorithmParams | AIIHAPAParams | None = None,
    x0: np.ndarray | None = None,
    seed: int = 0,
) -> AlgoResult:
    """Run the exact-prox specialization with optional all-call journaling."""
    p = params if isinstance(params, AIIHAPAParams) else AIIHAPAParams.from_mapping(params)
    p._validate()
    if p.oracle_journal_path is None:
        return _run_algorithm(instance, p, x0, seed)
    from sparse_recovery.oracle_verification import SparseOracleJournal
    journal = SparseOracleJournal(p.oracle_journal_path, p.oracle_journal_chunk_size)
    result = None
    try:
        result = _run_algorithm(instance, p, x0, seed, journal=journal)
        result.extra["oracle_journal_path"] = str(journal.path)
        result.extra["oracle_journal_candidate_count"] = journal.candidate_count
        return result
    except BaseException as exc:
        journal.event("run_exception", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        journal.close(completed=result is not None)


def _run_algorithm(
    instance: SparseRecoveryInstance,
    params: AIIHAPAParams,
    x0: np.ndarray | None = None,
    seed: int = 0,
    *,
    journal=None,
) -> AlgoResult:
    p = params if isinstance(params, AIIHAPAParams) else AIIHAPAParams.from_mapping(params)
    p._validate()
    if p.tau_min_factor is not None:
        lipschitz_f = spectral_norm_squared(instance.G)
        if lipschitz_f <= 0.0 or not np.isfinite(lipschitz_f):
            raise ValueError("AII-HAPA requires a finite positive L_f to scale tau_min")
        p = replace(
            p,
            tau_min=float(p.tau_min_factor) * float(lipschitz_f),
            tau_min_source="factor_L_f",
        )
    elif p.tau_min is None:
        lipschitz_f = spectral_norm_squared(instance.G)
        if lipschitz_f <= 0.0 or not np.isfinite(lipschitz_f):
            raise ValueError("AII-HAPA requires a finite positive L_f to set tau_min=L_f")
        p = replace(p, tau_min=float(lipschitz_f), tau_min_source="L_f")
    elif p.tau_min_source == "auto":
        p = replace(p, tau_min_source="explicit")
    algorithm = "aii_hapa"
    x = _positive_initial_x(instance, x0, seed, p.denom_tol)
    transposed_G = _cached_transpose(instance.G)
    v = np.zeros(instance.n, dtype=float)
    epsilon_k = float(p.initial_stationarity_epsilon)
    rows: list[dict[str, Any]] = []
    rel_window = RelativeDecreaseWindow(p.window_v)
    start = time.perf_counter()
    deadline = effective_deadline(start, p)
    if journal is not None:
        journal.event("context", parameters=p.resolved(), n=instance.n, m=instance.m,
                      k=instance.k, gamma=instance.gamma, vartheta=instance.vartheta,
                      seed=int(seed))

    total_surrogate_solves = 0
    total_curvature_backtracks = 0
    total_beta_reductions = 0
    total_phase_ii_entries = 0
    total_phase_ii_surrogate_solves = 0
    max_complete_eta_active_set_size = 0
    max_eta_active_set_size_lower_bound = 0
    completed_eta_active_set_enumerations = 0
    complete_eta_active_set_size_sum = 0
    incomplete_eta_active_set_enumerations = 0
    incomplete_eta_active_set_size_lower_bound_sum = 0
    max_incomplete_eta_active_set_size_lower_bound = 0

    try:
        current_state = _evaluate_point(instance, x, p.denom_tol)
    except DenominatorZeroError as exc:
        return failed_result(instance, x, rows, start, algorithm, "denominator_zero", str(exc))

    if p.diagnostic_history:
        _append_cached_history(
            rows,
            0,
            start,
            current_state,
            np.nan,
            0.0,
            "initial",
            **_nan_aii_history_fields(),
        )
    else:
        _append_cached_history(rows, 0, start, current_state, np.nan, 0.0, 'initial')
    stop_reason = "max_iter"

    for iteration in range(1, int(p.max_iter) + 1):
        if time.perf_counter() >= deadline:
            stop_reason = "time_limit"
            break

        base_state = current_state
        theta_k = float(base_state.objective)
        grad_base = np.asarray(transposed_G @ base_state.residual, dtype=float).reshape(-1)
        primary_branch = _PrimaryBranchView(base_state) if not p.diagnostic_history and journal is None else denominator_branch_from_indices(
            base_state.x,
            instance.gamma,
            base_state.active_indices,
            signs=base_state.active_signs,
            value=base_state.denominator,
            assume_sorted=True,
        )
        beta = float(p.beta_bar)
        beta_reductions = 0
        iteration_surrogate_solves = 0
        iteration_curvature_backtracks = 0
        accepted_trial: AdmissibleTrial | None = None
        accepted_state: PointState | None = None
        next_v: np.ndarray | None = None
        next_epsilon = float(epsilon_k)
        status_detail = "not_set"
        lyapunov_value = float("nan")
        m_k = float("nan")
        omega_k = float("nan")
        tau_hat = float("nan")
        phase_ii_branches_checked = 0
        phase_ii_best_delta = float("nan")
        phase_ii_best_branch_value = float("nan")
        phase_ii_entries = 0
        phase_ii_surrogate_solves = 0
        eta_active_set_size = float("nan")
        eta_active_set_size_lower_bound = 0
        eta_active_set_enumeration_complete = False
        theoretical_return = False

        while accepted_state is None and not theoretical_return:
            if time.perf_counter() >= deadline:
                stop_reason = "time_limit"
                break

            # A pass uses one common beta. The exact active branch is first,
            # followed by every other member of J_eta, in the HAPA order.
            # Keep only the best trial and maximum tau: the completed-scan
            # test never needs a list of all candidate vectors.
            m_k = 0.5 * float(p.tau_min) * beta * beta * float(v @ v)
            lyapunov_value = float("nan")
            omega_k = float("nan")
            tau_hat = 0.0
            best_trial = None
            attempt_branches_seen = 0
            attempt_offered_count = 0
            attempt_enumeration_complete = True
            eta_active_set_size = float("nan")
            eta_active_set_enumeration_complete = False
            if journal is not None:
                journal.event("pass_start", iteration=iteration, pass_index=beta_reductions,
                              beta=float(beta), epsilon_k=float(epsilon_k))

            def record_pass_end(reason=None):
                if journal is None:
                    return
                if reason is None:
                    reason = ("time_limit" if stop_reason == "time_limit" or time.perf_counter() >= deadline
                              else "scan_complete" if attempt_enumeration_complete
                              else "early_acceptance" if accepted_state is not None else "interrupted")
                journal.event("pass_end", iteration=iteration, pass_index=beta_reductions,
                              complete=bool(attempt_enumeration_complete),
                              attempted_branches=attempt_branches_seen,
                              offered_count=attempt_offered_count,
                              accepted=accepted_state is not None, stop_reason=reason)

            def ordered_branches():
                yield primary_branch
                for branch in iter_denominator_eta_active_branches(
                    base_state.x, instance.gamma, instance.k, p.active_set_eta
                ):
                    # Ignore cached scalar-value rounding in branch identity.
                    if (branch.indices, branch.signs) != (primary_branch.indices, primary_branch.signs):
                        yield branch

            for branch in ordered_branches():
                attempt_branches_seen += 1
                is_extra = attempt_branches_seen > 1
                if is_extra and attempt_branches_seen == 2:
                    phase_ii_entries += 1
                journal_options = {} if journal is None else dict(journal=journal, journal_context=dict(
                    iteration=iteration, pass_index=beta_reductions,
                    branch_ordinal=attempt_branches_seen, epsilon_k=float(epsilon_k),
                ))
                search = _compute_admissible_trial(
                    instance, base_state, grad_base, theta_k, branch,
                    beta, v, p, deadline,
                    **journal_options,
                )
                iteration_surrogate_solves += int(search.trials)
                iteration_curvature_backtracks += max(0, int(search.trials) - 1)
                if is_extra:
                    phase_ii_surrogate_solves += int(search.trials)
                if search.trial is None:
                    attempt_enumeration_complete = False
                    if search.stop_reason == "time_limit":
                        stop_reason = "time_limit"
                        break
                    record_pass_end(str(search.stop_reason))
                    return failed_result(
                        instance, base_state.x, rows, start, algorithm,
                        str(search.stop_reason), search.message,
                    )
                trial = search.trial
                attempt_offered_count += 1
                if is_extra:
                    phase_ii_branches_checked += 1
                tau_hat = max(tau_hat, float(trial.tau))
                if best_trial is None or trial.q_noninertial < best_trial.q_noninertial:
                    best_trial = trial

                w = trial.state.x - base_state.x if p.beta_bar > 0.0 else np.zeros_like(v)
                lyapunov_value = _acceptance_functional(base_state, trial.state, w, beta, v, p)
                keep_inertia = _less_equal_numerically(lyapunov_value, 0.0)
                select_trial = (
                    accepted_state is None
                    and np.isfinite(trial.state.objective)
                    and (trial.delta > epsilon_k or (m_k > epsilon_k and keep_inertia))
                )
                if journal is not None:
                    journal.event("offer", candidate_id=trial.subproblem.extra["journal_candidate_id"],
                                  iteration=iteration, pass_index=beta_reductions,
                                  keep_inertia=bool(keep_inertia), selected=bool(select_trial),
                                  delta=float(trial.delta), lyapunov=float(lyapunov_value))
                if select_trial:
                    accepted_trial = trial
                    accepted_state = trial.state
                    next_v = w if keep_inertia else np.zeros_like(v)
                    prefix = "phase_ii" if is_extra else "phase_i"
                    status_detail = prefix + ("_descent" if trial.delta > epsilon_k else "_inertia_control")
                    phase_ii_best_delta = float(trial.delta) if is_extra else float("nan")
                    phase_ii_best_branch_value = float(trial.branch.value) if is_extra else float("nan")
                    if not p.force_full_scan:
                        attempt_enumeration_complete = False
                        break

            record_pass_end()
            eta_active_set_size_lower_bound = max(eta_active_set_size_lower_bound, attempt_branches_seen)
            max_eta_active_set_size_lower_bound = max(max_eta_active_set_size_lower_bound, attempt_branches_seen)
            if attempt_enumeration_complete:
                eta_active_set_size = float(attempt_branches_seen)
                eta_active_set_enumeration_complete = True
                completed_eta_active_set_enumerations += 1
                complete_eta_active_set_size_sum += attempt_branches_seen
                max_complete_eta_active_set_size = max(max_complete_eta_active_set_size, attempt_branches_seen)
            else:
                incomplete_eta_active_set_enumerations += 1
                incomplete_eta_active_set_size_lower_bound_sum += attempt_branches_seen
                max_incomplete_eta_active_set_size_lower_bound = max(max_incomplete_eta_active_set_size_lower_bound, attempt_branches_seen)
            if accepted_state is not None and p.force_full_scan:
                selected_w = accepted_state.x - base_state.x if p.beta_bar > 0.0 else np.zeros_like(v)
                lyapunov_value = _acceptance_functional(base_state, accepted_state, selected_w, beta, v, p)
            if time.perf_counter() >= deadline:
                stop_reason = "time_limit"
            if stop_reason == "time_limit" or accepted_state is not None:
                break

            # Only a completed scan with excessive inertia starts another pass.
            if m_k > epsilon_k:
                if beta_reductions >= int(p.max_beta_reductions):
                    return failed_result(
                        instance, base_state.x, rows, start, algorithm,
                        "beta_reduction_failed",
                        f"No accepted index after {beta_reductions} beta reductions",
                    )
                beta /= float(p.gamma_tau)
                beta_reductions += 1
                total_beta_reductions += 1
                continue

            if attempt_branches_seen == 1:
                phase_ii_entries += 1
            assert best_trial is not None
            if not np.isfinite(best_trial.state.objective):
                stop_reason = "denominator_floor"
                break
            accepted_trial = best_trial
            phase_ii_best_delta = float(best_trial.delta)
            phase_ii_best_branch_value = float(best_trial.branch.value)
            omega_k = (0.5 * tau_hat * beta * beta * float(v @ v) if p.c == 0.0 else
                       (np.sqrt(p.c*epsilon_k) + np.sqrt(tau_hat/2.0)*beta*np.linalg.norm(v))**2)
            will_return = _stationarity_gap_satisfied(best_trial.delta + omega_k, p.stationarity_epsilon)
            if journal is not None:
                journal.event("verification", iteration=iteration, pass_index=beta_reductions,
                              best_candidate_id=best_trial.subproblem.extra["journal_candidate_id"],
                              omega=float(omega_k), theoretical_return=bool(will_return))
            if will_return:
                theoretical_return = True
                stop_reason = "surrogate_gap"
                status_detail = "surrogate_gap_return"
                break

            zero = np.zeros_like(v)
            lyapunov_value = _acceptance_functional(base_state, best_trial.state, zero, beta, v, p)
            if _less_equal_numerically(lyapunov_value, 0.0):
                accepted_state = best_trial.state
                status_detail = "phase_ii_tolerance_reduced"
            else:
                # Algorithm 2 explicitly permits an in-place tolerance update.
                # It must not reduce beta and recompute this completed scan.
                accepted_state = base_state
                status_detail = "phase_ii_in_place_tolerance_reduced"
            next_v = zero
            next_epsilon = epsilon_k / float(p.tolerance_decay)

        total_surrogate_solves += iteration_surrogate_solves
        total_curvature_backtracks += iteration_curvature_backtracks
        total_phase_ii_entries += phase_ii_entries
        total_phase_ii_surrogate_solves += phase_ii_surrogate_solves
        if stop_reason in {"time_limit", "denominator_floor"}:
            break

        if theoretical_return:
            trial = accepted_trial
            if p.diagnostic_history:
                _append_cached_history(
                    rows,
                    iteration,
                    start,
                    base_state,
                    0.0,
                    0.0,
                    status_detail,
                    subproblem_status=trial.subproblem.status if trial is not None else "exact",
                    subproblem_objective=trial.subproblem.objective if trial is not None else np.nan,
                    subproblem_iterations=trial.subproblem.iterations if trial is not None else 1,
                    subproblem_residual=0.0,
                    theta_k=theta_k,
                    tau=tau_hat,
                    epsilon_k=epsilon_k,
                    epsilon_k_before=epsilon_k,
                    epsilon_k_after=epsilon_k,
                    lambda_k=theta_k,
                    beta=beta,
                    beta_reductions=beta_reductions,
                    v_norm_before=float(np.linalg.norm(v)),
                    v_norm_after=float(np.linalg.norm(v)),
                    m_k=m_k,
                    lyapunov_value=lyapunov_value,
                    curvature_trials=iteration_surrogate_solves,
                    curvature_backtracks=iteration_curvature_backtracks,
                    surrogate_solves=iteration_surrogate_solves,
                    inner_error_norm=0.0,
                    omega_k=omega_k,
                    tau_hat=tau_hat,
                    phase_ii_entries=phase_ii_entries,
                    eta_active_set_size=eta_active_set_size,
                    eta_active_set_size_lower_bound=eta_active_set_size_lower_bound,
                    eta_active_set_enumeration_complete=eta_active_set_enumeration_complete,
                    phase_ii_surrogate_solves=phase_ii_surrogate_solves,
                    theoretical_return=True,
                    screening_policy="exact_eta_active_branches",
                    phase_ii_branches_checked=phase_ii_branches_checked,
                    phase_ii_best_delta=phase_ii_best_delta,
                    phase_ii_best_branch_value=phase_ii_best_branch_value,
                    denominator_before=base_state.denominator,
                    denominator_after=base_state.denominator,
                    numerator_before=base_state.numerator,
                    numerator_after=base_state.numerator,
                    parametric_descent=phase_ii_best_delta,
                )
            else:
                _append_cached_history(rows, iteration, start, base_state, 0.0, 0.0, status_detail)
            break

        if accepted_state is None or accepted_trial is None or next_v is None:
            return failed_result(
                instance,
                base_state.x,
                rows,
                start,
                algorithm,
                "internal_error",
                "AII-HAPA outer iteration ended without an update or theoretical return",
            )

        rel = (base_state.objective - accepted_state.objective) / max(1.0, abs(base_state.objective))
        step_norm = float(np.linalg.norm(accepted_state.x - base_state.x))
        if p.diagnostic_history:
            _append_cached_history(
                rows,
                iteration,
                start,
                accepted_state,
                rel,
                step_norm,
                status_detail,
                subproblem_status=accepted_trial.subproblem.status,
                subproblem_objective=accepted_trial.subproblem.objective,
                subproblem_iterations=accepted_trial.subproblem.iterations,
                subproblem_residual=accepted_trial.subproblem.residual,
                theta_k=theta_k,
                tau=accepted_trial.tau,
                epsilon_k=next_epsilon,
                epsilon_k_before=epsilon_k,
                epsilon_k_after=next_epsilon,
                lambda_k=theta_k,
                beta=beta,
                beta_reductions=beta_reductions,
                v_norm_before=float(np.linalg.norm(v)),
                v_norm_after=float(np.linalg.norm(next_v)),
                m_k=m_k,
                lyapunov_value=lyapunov_value,
                curvature_trials=iteration_surrogate_solves,
                curvature_backtracks=iteration_curvature_backtracks,
                surrogate_solves=iteration_surrogate_solves,
                inner_error_norm=0.0,
                omega_k=omega_k,
                tau_hat=tau_hat,
                phase_ii_entries=phase_ii_entries,
                eta_active_set_size=eta_active_set_size,
                eta_active_set_size_lower_bound=eta_active_set_size_lower_bound,
                eta_active_set_enumeration_complete=eta_active_set_enumeration_complete,
                phase_ii_surrogate_solves=phase_ii_surrogate_solves,
                theoretical_return=False,
                screening_policy="exact_eta_active_branches",
                phase_ii_branches_checked=phase_ii_branches_checked,
                phase_ii_best_delta=phase_ii_best_delta,
                phase_ii_best_branch_value=phase_ii_best_branch_value,
                denominator_before=base_state.denominator,
                denominator_after=accepted_state.denominator,
                numerator_before=base_state.numerator,
                numerator_after=accepted_state.numerator,
                parametric_descent=accepted_trial.delta,
            )
        else:
            _append_cached_history(rows, iteration, start, accepted_state, rel, step_norm, status_detail)

        if rows[-1]["window_eligible"]:
            rel_window.append(float(rel))
        current_state = accepted_state
        v = next_v
        epsilon_k = float(next_epsilon)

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

    if journal is not None:
        journal.event("run_end", total_surrogate_solves=total_surrogate_solves,
                      termination_reason=stop_reason)
    return finalize_result(
        instance,
        current_state.x,
        rows,
        start,
        algorithm,
        stop_reason,
        _result_extra(
            p,
            total_surrogate_solves,
            total_curvature_backtracks,
            total_beta_reductions,
            total_phase_ii_entries,
            total_phase_ii_surrogate_solves,
            max_complete_eta_active_set_size,
            max_eta_active_set_size_lower_bound,
            completed_eta_active_set_enumerations,
            complete_eta_active_set_size_sum,
            incomplete_eta_active_set_enumerations,
            incomplete_eta_active_set_size_lower_bound_sum,
            max_incomplete_eta_active_set_size_lower_bound,
        ),
    )
