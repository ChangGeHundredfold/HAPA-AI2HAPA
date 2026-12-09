"""Five native, unshifted Sharpe outer methods using one certified oracle.

The model is N(x)=max_i(r_i-A_i x), D(x)=max_j(x' C_j x), x in
the probability simplex.  In manuscript notation f=0 and h=N.  There is
no epigraph risk coordinate and no shift of the numerator.

The fixed-gap solves are numerical proxies for exact outer subproblems.
For HAPA/AI2HAPA their observed gap bounds also enter the surrogate-return
certificate.  AI2HAPA retains the manuscript working-tolerance controller;
only its requested inner target has the disclosed common numerical floor.
"""
from __future__ import annotations

import time
from typing import Any, Mapping

import numpy as np

from .protocol_oracle import ProtocolOracle as SharedOracle
from .component_engine import ComponentEngine


METHODS = ("dpa", "pgsa_be", "enhanced_epsa", "hapa", "ai2hapa")
DEFAULTS = {
    "time_limit": 120.0,
    "max_iter": 500,
    "step_tol": 1e-8,
    "gap_target": 1e-8,
    "epsilon0": 0.1,
    "epsilon": 1e-6,
    "eta": 0.01,
    "gamma_epsilon": 4.0,
    "tau": 0.30,
    "tau_min": 0.30,
    "gamma_tau": 2.0,
    "beta": 0.65,
    "c": 0.5,
    "pgsa_alpha": 0.5,
    "pgsa_beta": 0.5,
    "pgsa_epsilon": 1e-3,
    "enhanced_stepsize": 0.5,
    "enhanced_epsilon_active": 1e-8,
    "max_inertia_scans": 100,
    "max_tau_backtracks": 100,
    "oracle_options": {},
    "reuse_components": True,
    "relative_gap_guard": True,
}


def components(x, A, r, C):
    """Return numerator, denominator, branch values, and branch C_j x."""
    cx = np.einsum("aij,j->ai", C, x, optimize=False)
    values = cx @ x
    numerator = float(np.max(r - A @ x))
    denominator = float(np.max(values))
    if not np.isfinite(numerator + denominator) or denominator <= 0:
        raise ValueError("Native ratio requires finite N and strictly positive D.")
    return numerator, denominator, values, cx


def relative_step(candidate, current):
    return float(np.linalg.norm(candidate - current) /
                 max(np.finfo(float).eps, float(np.linalg.norm(current))))


def merit_acceptance(numerator, denominator, theta, w_norm_sq,
                     v_norm_sq, old_denominator, beta, tau_min):
    """Manuscript A_k(y,w;beta), with tau_min (never tau/8)."""
    return float(numerator / denominator - theta + tau_min *
                 (w_norm_sq / denominator - beta * v_norm_sq / old_denominator))


def inertia_threshold(tau_min, beta, v_norm_sq):
    """Manuscript m_{k,r}; independent of the trial/backtracked tau."""
    return float(0.5 * tau_min * beta * beta * v_norm_sq)


def _active_order(values, eta):
    primary = int(np.argmax(values))
    enlarged = np.flatnonzero(values >= float(values[primary]) - eta)
    return [primary] + [int(j) for j in enlarged if j != primary]


class _RunStop(Exception):
    def __init__(self, status, info=None):
        super().__init__(status)
        self.status = status
        self.info = info or {}


def _parameters(config):
    p = dict(DEFAULTS)
    p["oracle_options"] = dict(DEFAULTS["oracle_options"])
    supplied = dict(config or {})
    aliases = {"time_limit_sec": "time_limit", "rel_step_tol": "step_tol",
               "epsilon_0": "epsilon0", "gamma_eps": "gamma_epsilon",
               "eps0": "epsilon0", "eps": "epsilon", "bar_beta": "beta"}
    for alias, canonical in aliases.items():
        if alias in supplied and canonical not in supplied:
            supplied[canonical] = supplied[alias]
    p.update(supplied)
    for key in ("time_limit", "gap_target", "step_tol", "epsilon0", "eta",
                "tau", "tau_min", "pgsa_alpha", "enhanced_stepsize",
                "enhanced_epsilon_active"):
        if not np.isfinite(p[key]) or float(p[key]) <= 0:
            raise ValueError(f"{key} must be finite and positive.")
    if not 0 <= float(p["epsilon"]) < float(p["epsilon0"]):
        raise ValueError("Require 0 <= epsilon < epsilon0.")
    if float(p["gamma_epsilon"]) <= 1 or float(p["gamma_tau"]) <= 1:
        raise ValueError("Both gamma_epsilon and gamma_tau must exceed one.")
    if not 0 <= float(p["beta"]) < 1 or float(p["c"]) < 0:
        raise ValueError("Require beta in [0,1) and c >= 0.")
    beta_pg, eps_pg = float(p["pgsa_beta"]), float(p["pgsa_epsilon"])
    if not 0 <= beta_pg < 1 or not 0 < eps_pg < 1 - beta_pg ** 2:
        raise ValueError("Invalid PGSA-BE extrapolation/backtracking parameters.")
    for key in ("max_iter", "max_inertia_scans", "max_tau_backtracks"):
        if int(p[key]) < 1:
            raise ValueError(f"{key} must be positive.")
    return p


class _Run:
    def __init__(self, method, A, r, C, config, started_at):
        self.method = method
        self.p = _parameters(config)
        self.start = started_at
        self.deadline = started_at + float(self.p["time_limit"])
        self.A = np.asarray(A, dtype=float)
        self.r = np.asarray(r, dtype=float).reshape(-1)
        self.C = np.asarray(C, dtype=float)
        if self.A.ndim != 2 or self.r.size != self.A.shape[0]:
            raise ValueError("A must be m by n and r must have length m.")
        n = self.A.shape[1]
        if self.C.ndim != 3 or self.C.shape[1:] != (n, n) or not len(self.C):
            raise ValueError("C must have shape (number_of_branches,n,n).")
        x0 = self.p.get("x0")
        self.x = np.full(n, 1.0 / n) if x0 is None else np.asarray(x0, dtype=float).copy()
        if self.x.shape != (n,) or not np.all(np.isfinite(self.x)) or \
                abs(float(np.sum(self.x)) - 1) > 1e-10 or np.min(self.x) < 0:
            raise ValueError("x0 must be a feasible simplex point.")
        self.history = []
        self.inner_events = []
        self.trajectory = []
        self.counts = {key: 0 for key in (
            "oracle_calls", "inner_iterations", "complete_scans",
            "additional_index_solves", "early_acceptances", "tolerance_reductions",
            "inertia_reductions", "retained_inertia_updates", "tau_backtracks",
            "backtracks", "candidate_updates", "effective_updates", "control_noops",
            "failed_inner_calls", "fixed_floor_calls", "completed_iterations")}
        self.status = "iteration_limit"
        self.oracle = SharedOracle(self.A, self.r, **dict(self.p["oracle_options"]))
        self.last_relative_step = None
        self.engine = ComponentEngine(self.A,self.r,self.C,enabled=bool(self.p["reuse_components"]))

    def comp(self, x):
        return self.engine.evaluate(x)

    def solve(self, center, linear, tau, target, *, iteration, branch, scan=0):
        if time.perf_counter() >= self.deadline:
            raise _RunStop("time_limit", {"status": "deadline_before_inner_call"})
        self.counts["oracle_calls"] += 1
        try:
            y, raw_info = self.oracle.solve(center, linear, tau, target, self.deadline)
            info = dict(raw_info)
        except Exception as exc:
            info = {"status": "exception", "target_met": False,
                    "exception": f"{type(exc).__name__}: {exc}"}
            y = None
        event = {"iteration": iteration, "branch": int(branch), "scan": scan,
                 "tau": float(tau), "target": float(target), **info}
        self.inner_events.append(event)
        self.counts["inner_iterations"] += int(info.get("iterations", 0))
        gap = float(info.get("gap_upper", float("inf")))
        valid_gap = np.isfinite(gap) and 0 <= gap <= target * (1 + 1e-12)
        valid_point = y is not None and np.shape(y) == np.shape(self.x) and \
            np.all(np.isfinite(y)) and abs(float(np.sum(y)) - 1) <= 1e-8 and \
            float(np.min(y)) >= -1e-10
        if not bool(info.get("target_met", False)) or not valid_gap or not valid_point:
            self.counts["failed_inner_calls"] += 1
            reason = "time_limit" if info.get("status") == "deadline" or \
                time.perf_counter() >= self.deadline else "inner_failed"
            raise _RunStop(reason, event)
        if time.perf_counter() >= self.deadline:
            raise _RunStop("time_limit", event)
        return np.asarray(y, dtype=float), info

    def update(self, iteration, y, phase, *, candidate_update=True, **details):
        old = self.x
        n, d, _, _ = self.comp(y)
        rel = relative_step(y, old)
        dx = y - old
        self.counts["completed_iterations"] += 1
        if candidate_update:
            self.counts["candidate_updates"] += 1
            self.counts["effective_updates"] += int(float(dx @ dx) > 0)
        else:
            self.counts["control_noops"] += 1
        record = {"iteration": iteration, "phase": phase,
                  "objective": n / d, "numerator": n, "denominator": d,
                  "relative_step": rel, "step_norm_squared": float(dx @ dx),
                  "candidate_update": bool(candidate_update),
                  "control_noop": not candidate_update, **details,
                  "elapsed": time.perf_counter() - self.start}
        self.history.append(record)
        self.last_relative_step = rel
        self.x = y.copy()
        if self.p.get("capture_trajectory", False):
            self.trajectory.append(self.x.copy())
        if time.perf_counter() >= self.deadline:
            self.status = "time_limit"
            return True
        # A controller fallback that deliberately retains x is not a new iterate.
        # Its zero step must not masquerade as relative-step convergence.
        achieved = details.get("scan_max_inner_gap_upper", details.get("inner_gap_upper", float("inf")))
        precise = (not self.p["relative_gap_guard"]) or achieved <= float(self.p["gap_target"])*(1+1e-12)
        if candidate_update and precise and rel < float(self.p["step_tol"]):
            self.status = "relative_step"
            return True
        return False

    def failure(self, iteration, failure):
        self.status = failure.status
        self.history.append({"iteration": iteration, "phase": failure.status,
                             "completed": False, "failure": failure.info,
                             "elapsed": time.perf_counter() - self.start})

    def result(self):
        # All pure endpoint diagnostics are outside method timing.
        seconds = time.perf_counter() - self.start
        n, d, _, _ = self.comp(self.x)
        parameters = dict(self.p)
        if "x0" in parameters:
            parameters["x0"] = np.asarray(parameters["x0"]).tolist()
        parameters.update({
            "model": "native_unshifted_simplex",
            "smooth_numerator_component": "f=0; h=max_i(r_i-A_i x)",
            "relative_step_definition": "norm(x_next-x)/max(machine_eps,norm(x)) < step_tol",
            "relative_step_on_control_noop": False,
            "gap_floor_convention": "fixed t=gap_target; AI target=max(c*epsilon_k,t); omega uses max observed gap_upper in full scan",
            "hapa_numerical_proxy": "fixed-gap solves; observed gap included in surrogate return",
            "scan_order": "argmax first, then remaining enlarged-active indices in increasing order",
            "timing": "includes method setup, inner solves, and online bounds; excludes offline endpoint residual",
        })
        return {"method": self.method, "x": self.x, "seconds": seconds,
                "status": self.status, "termination_reason": self.status,
                "iterations": self.counts["completed_iterations"],
                "history": self.history, "parameters": parameters,
                "counts": {**self.counts, **self.engine.stats()}, "inner_events": self.inner_events,
                "objective": n / d, "numerator": n, "denominator": d,
                "relative_step": self.last_relative_step,
                "trajectory": self.trajectory}


def _candidate(run, x, theta, values, cx, j, beta, v, tau, target, iteration, scan):
    grad = 2 * cx[j]
    y, info = run.solve(x + beta * v, -theta * grad, tau, target,
                        iteration=iteration, branch=j, scan=scan)
    ny, dy, _, _ = run.comp(y)
    step = y - x
    step2 = float(step @ step)
    q = float(ny + 0.5 * tau * step2 - theta * (values[j] + grad @ step))
    return {"y": y, "N": ny, "D": dy, "delta": float(theta * dy - ny),
            "q": q, "tau": float(tau), "step2": step2, "j": int(j),
            "inner": info, "majorization_margin": float(q + theta * dy - ny)}


def _hybrid(run, inertial):
    p = run.p
    v = np.zeros_like(run.x)
    epsk = float(p["epsilon0"])
    tau_min = float(p["tau_min"])
    beta_bar = float(p["beta"]) if inertial else 0.0
    for k in range(1, int(p["max_iter"]) + 1):
        try:
            if time.perf_counter() >= run.deadline:
                raise _RunStop("time_limit", {"status": "deadline_before_outer_iteration"})
            x = run.x
            n, d, values, cx = run.comp(x)
            theta = n / d
            if theta < 0:
                raise ValueError("Hybrid native model requires nonnegative numerator.")
            indices = _active_order(values, float(p["eta"]))
            v2 = float(v @ v)
            accepted = False
            for scan in range(int(p["max_inertia_scans"]) if inertial else 1):
                beta = beta_bar / float(p["gamma_tau"]) ** scan
                m = inertia_threshold(tau_min, beta, v2) if inertial else 0.0
                trials = []
                selected = None
                target = max(float(p["c"]) * epsk, float(p["gap_target"])) \
                    if inertial else float(p["gap_target"])
                for j in indices:
                    tau = tau_min if inertial else float(p["tau"])
                    for backtrack in range(int(p["max_tau_backtracks"])):
                        if inertial and float(p["c"]) * epsk < float(p["gap_target"]):
                            run.counts["fixed_floor_calls"] += 1
                        item = _candidate(run, x, theta, values, cx, j, beta, v,
                                          tau, target, k, scan)
                        scale = 1 + abs(item["q"]) + abs(item["delta"])
                        if item["majorization_margin"] >= -128 * np.finfo(float).eps * scale:
                            break
                        if not inertial:
                            raise _RunStop("majorization_failed", {"branch": j, "tau": tau})
                        tau *= float(p["gamma_tau"])
                        run.counts["tau_backtracks"] += 1
                    else:
                        raise _RunStop("tau_backtracking_limit", {"branch": j})
                    proposed_w2 = item["step2"] if beta_bar > 0 else 0.0
                    aval = merit_acceptance(item["N"], item["D"], theta,
                        proposed_w2, v2, d, beta, tau_min) if inertial else 0.0
                    item["acceptance"] = aval
                    trials.append(item)
                    if j != indices[0]:
                        run.counts["additional_index_solves"] += 1
                    if item["delta"] > epsk or (inertial and m > epsk and aval <= 0):
                        selected = item
                        run.counts["early_acceptances"] += 1
                        break
                full_scan = len(trials) == len(indices)
                run.counts["complete_scans"] += int(full_scan)
                max_gap = max(float(t["inner"]["gap_upper"]) for t in trials)
                tauhat = max(t["tau"] for t in trials)
                omega = 0.0
                certificate = None
                oldeps = epsk
                candidate_update = True
                if selected is not None:
                    y = selected["y"]
                    vnext = y - x if inertial and selected["acceptance"] <= 0 and beta_bar > 0 else np.zeros_like(v)
                    phase = "descent" if selected["delta"] > epsk else "inertial_merit"
                    epsnext = epsk
                else:
                    if inertial and m > epsk:
                        run.counts["inertia_reductions"] += 1
                        continue
                    selected = min(trials, key=lambda t: t["q"])
                    omega = float((np.sqrt(max_gap) + np.sqrt(tauhat / 2) * beta * np.sqrt(v2)) ** 2)
                    certificate = float(selected["delta"] + omega)
                    if certificate <= float(p["epsilon"]):
                        run.status = "surrogate_gap_return"
                        run.update(k, x.copy(), "surrogate_gap_return", candidate_update=False,
                            epsilon_k=oldeps, epsilon_next=epsk, delta=selected["delta"],
                            omega=omega, surrogate_certificate=certificate, beta=beta,
                            v_norm_squared=v2, m=m, tau_min=tau_min, tauhat=tauhat,
                            tau=selected["tau"], selected_branch=selected["j"],
                            candidate_count=len(trials), active_count=len(indices), full_scan=True,
                            inner_gap_upper=float(selected["inner"]["gap_upper"]),
                            scan_max_inner_gap_upper=max_gap, inner_target=target,
                            scan=scan, merit_acceptance=selected["acceptance"])
                        return
                    aval0 = merit_acceptance(selected["N"], selected["D"], theta,
                        0.0, v2, d, beta, tau_min) if inertial else 0.0
                    y = selected["y"] if not inertial or aval0 <= 0 else x.copy()
                    candidate_update = not inertial or aval0 <= 0
                    vnext = np.zeros_like(v)
                    epsnext = epsk / float(p["gamma_epsilon"])
                    run.counts["tolerance_reductions"] += 1
                    phase = "tolerance_reduction" if candidate_update else "control_noop"
                run.counts["retained_inertia_updates"] += int(float(vnext @ vnext) > 0)
                aval0 = merit_acceptance(selected["N"], selected["D"], theta,
                    0.0, v2, d, beta, tau_min) if inertial else 0.0
                stop = run.update(k, y, phase, candidate_update=candidate_update,
                    epsilon_k=oldeps, epsilon_next=epsnext, delta=selected["delta"],
                    omega=omega, surrogate_certificate=certificate, beta=beta,
                    v_norm_squared=v2, retained_v_norm_squared=float(vnext @ vnext),
                    proposed_w_norm_squared=selected["step2"] if beta_bar > 0 else 0.0,
                    m=m, tau_min=tau_min, tauhat=tauhat, tau=selected["tau"],
                    selected_branch=selected["j"], candidate_count=len(trials),
                    active_count=len(indices), full_scan=full_scan, scan=scan,
                    inner_gap_upper=float(selected["inner"]["gap_upper"]),
                    scan_max_inner_gap_upper=max_gap, inner_target=target,
                    merit_acceptance=selected["acceptance"], merit_acceptance_zero=aval0,
                    majorization_margin=selected["majorization_margin"])
                v, epsk = vnext, epsnext
                accepted = True
                if stop:
                    return
                break
            if not accepted:
                raise _RunStop("inertia_scan_limit", {"iteration": k})
        except _RunStop as failure:
            run.failure(k, failure)
            return


def _baseline(run):
    p = run.p
    previous = run.x.copy()
    for k in range(1, int(p["max_iter"]) + 1):
        try:
            if time.perf_counter() >= run.deadline:
                raise _RunStop("time_limit", {"status": "deadline_before_outer_iteration"})
            x = run.x
            n, d, values, cx = run.comp(x)
            theta = n / d
            primary = int(np.argmax(values))
            target = float(p["gap_target"])
            extra = {}
            if run.method == "dpa":
                # DPA is the full convex parametric problem after linearizing
                # the active denominator.  No proximal regularizer is added.
                y, info = run.solve(x, -theta * 2 * cx[primary], 0.0, target,
                                    iteration=k, branch=primary)
                phase, branch = "dpa_parametric_lp", primary
                extra["tau"] = 0.0
            elif run.method == "pgsa_be":
                alpha, beta = float(p["pgsa_alpha"]), float(p["pgsa_beta"])
                linear = -theta * 2 * cx[primary]
                y, info = run.solve(x + beta * (x - previous), linear, 1 / alpha,
                                    target, iteration=k, branch=primary)
                _, dy, _, _ = run.comp(y)
                ratio = dy / d
                threshold = beta ** 2 / (1 - float(p["pgsa_epsilon"]))
                backtracked = ratio < threshold
                if backtracked:
                    run.counts["backtracks"] += 1
                    y, info = run.solve(x, linear, 1 / alpha, target,
                                        iteration=k, branch=primary)
                phase = "pgsa_be_backtrack" if backtracked else "pgsa_be_prox"
                branch = primary
                extra = {"alpha": alpha, "beta": beta, "tau": 1 / alpha,
                         "backtracked": bool(backtracked),
                         "denominator_ratio": ratio, "backtracking_threshold": threshold}
            else:
                tau = 1 / float(p["enhanced_stepsize"])
                indices = _active_order(values, float(p["enhanced_epsilon_active"]))
                candidates = []
                for j in indices:
                    item = _candidate(run, x, theta, values, cx, j, 0.0,
                        np.zeros_like(x), tau, target, k, 0)
                    item["score"] = float(-item["delta"] + 0.5 * tau * item["step2"])
                    candidates.append(item)
                    run.counts["additional_index_solves"] += int(j != indices[0])
                run.counts["complete_scans"] += 1
                selected = min(candidates, key=lambda t: t["score"])
                y, info, branch = selected["y"], selected["inner"], selected["j"]
                phase = "enhanced_epsa_multi_branch_prox"
                extra = {"tau": tau, "stepsize": float(p["enhanced_stepsize"]),
                         "candidate_count": len(candidates), "active_indices": indices,
                         "candidate_scores": [t["score"] for t in candidates],
                         "selected_score": selected["score"]}
            old = x.copy()
            stop = run.update(k, y, phase, selected_branch=branch,
                inner_gap_upper=float(info["gap_upper"]), inner_target=target, **extra)
            previous = old
            if stop:
                return
        except _RunStop as failure:
            run.failure(k, failure)
            return


def run_method(method: str, A, r, C, config: Mapping[str, Any] | None = None):
    """Run a native method; all per-method initialization is included in seconds.

    Config's common keys are time_limit, max_iter, step_tol, gap_target, x0,
    oracle_options.  Other effective defaults are exposed in ``parameters``.
    A failed/deadline inner solve is logged and its point is never applied.
    """
    started_at = time.perf_counter()
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose one of {METHODS}.")
    run = _Run(method, A, r, C, config, started_at)
    try:
        if method in ("hapa", "ai2hapa"):
            _hybrid(run, inertial=method == "ai2hapa")
        else:
            _baseline(run)
        return run.result()
    finally:
        close = getattr(run.oracle, "close", None)
        if close is not None:
            close()
