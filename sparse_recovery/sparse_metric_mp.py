"""Offline sparse-recovery proximal residual in direct MP arithmetic.

The endpoint is interpreted as the exact collection of its stored floating-point
coordinates.  Ties in the top-k denominator are strict equalities, not tolerance
bands.  The largest residual over all strictly active branches is found by
coordinate gains, so tied supports need not be enumerated.

This is an MP evaluation, not an interval-arithmetic certificate.  No rounding
error bound or verified absolute-error claim is made by this module.
"""

from __future__ import annotations

import math
import time

import mpmath
import numpy as np
from scipy import sparse


def _as_mpf(ctx, value):
    # Converting through Python float preserves the actual IEEE input value;
    # converting its short decimal repr would evaluate a different endpoint.
    if isinstance(value, (int, np.integer)):
        return ctx.mpf(int(value))
    return ctx.mpf(float(value))


def _soft_clip(ctx, value, threshold, bound):
    if value > threshold:
        return min(bound, value - threshold)
    if value < -threshold:
        return max(-bound, value + threshold)
    return ctx.zero


def evaluate_sparse_mp(instance, x, tau, *, precision_digits=80):
    """Evaluate ``max_j ||tau*(x-prox_j(x))||`` without changing ``x``.

    ``instance`` supplies G, y, gamma (the l1 coefficient), k and vartheta.
    Dense and scipy sparse matrices are accepted.  Every matrix product and
    scalar operation involved in the metric uses the requested MP precision.
    ``tau`` is the supplied curvature, interpreted at its stored precision.
    """
    started = time.perf_counter()
    if precision_digits < 30:
        raise ValueError("At least 30 decimal digits are required")
    ctx = mpmath.mp.clone()
    ctx.dps = int(precision_digits)
    x_array = np.asarray(x).reshape(-1)
    y_array = np.asarray(instance.y).reshape(-1)
    if not np.all(np.isfinite(x_array)) or not np.all(np.isfinite(y_array)):
        raise ValueError("Endpoint and observations must be finite")
    matrix = instance.G
    if sparse.issparse(matrix):
        csr = matrix.tocsr(copy=False)
    else:
        dense = np.asarray(matrix)
        if dense.ndim != 2:
            raise ValueError("G must be a matrix")
        csr = sparse.csr_matrix(dense)
    rows, n = csr.shape
    if n != x_array.size or rows != y_array.size:
        raise ValueError("Incompatible dimensions for G, x and y")
    if not np.all(np.isfinite(csr.data)):
        raise ValueError("G must be finite")
    k = int(instance.k)
    if not 1 <= k <= n or k != instance.k:
        raise ValueError("k must be an integer between 1 and len(x)")
    tau_mp = _as_mpf(ctx, tau)
    gamma = _as_mpf(ctx, instance.gamma)
    bound = _as_mpf(ctx, instance.vartheta)
    if not ctx.isfinite(tau_mp) or tau_mp <= 0:
        raise ValueError("tau must be finite and positive")
    if not ctx.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    if not ctx.isfinite(bound) or bound <= 0:
        raise ValueError("vartheta must be finite and positive")

    x_mp = [_as_mpf(ctx, value) for value in x_array]
    abs_x = [abs(value) for value in x_mp]
    sorted_abs = sorted(abs_x, reverse=True)
    cutoff = sorted_abs[k - 1]
    denominator = gamma * ctx.fsum(sorted_abs[:k])
    if denominator <= 0:
        raise ValueError("The sparse fractional objective has zero denominator")

    # Keep one MP copy of the CSR values so both products use exactly the same
    # data conversion.  CSR duplicate entries are deliberately left intact;
    # fsum includes every stored entry without a preliminary double summation.
    data = [_as_mpf(ctx, value) for value in csr.data]
    indices, indptr = csr.indices, csr.indptr
    fit_residual = []
    for row in range(rows):
        lo, hi = int(indptr[row]), int(indptr[row + 1])
        fit_residual.append(ctx.fsum(data[p] * x_mp[int(indices[p])]
                                     for p in range(lo, hi))
                            - _as_mpf(ctx, y_array[row]))
    numerator = (ctx.fsum(value * value for value in fit_residual) / 2
                 + gamma * ctx.fsum(abs_x))
    theta = numerator / denominator

    # Transpose the CSR *structure* only.  Integer labels map column entries
    # back to the one MP data copy.  Unlike Python tuple lists this has modest
    # overhead even for a matrix with millions of entries.  No duplicate
    # summation is requested, and the original matrix is never changed.
    column_map = sparse.csr_matrix(
        (np.arange(csr.nnz, dtype=np.int64), indices, indptr),
        shape=csr.shape).tocsc()
    gradient = []
    for column in range(n):
        lo, hi = int(column_map.indptr[column]), int(column_map.indptr[column + 1])
        gradient.append(ctx.fsum(
            data[int(column_map.data[q])] * fit_residual[int(column_map.indices[q])]
            for q in range(lo, hi)))
    del column_map, data

    threshold = gamma / tau_mp
    shift = theta * threshold
    off, on = [], []
    for value, grad in zip(x_mp, gradient):
        base = value - grad / tau_mp
        off.append(_soft_clip(ctx, base, threshold, bound))
        plus = _soft_clip(ctx, base + shift, threshold, bound)
        minus = _soft_clip(ctx, base - shift, threshold, bound)
        if value > 0:
            on.append(plus)
        elif value < 0:
            on.append(minus)
        else:
            on.append(plus if abs(value - plus) >= abs(value - minus)
                      else minus)
    squared_off = [(tau_mp * (value - prox)) ** 2
                   for value, prox in zip(x_mp, off)]
    squared_on = [(tau_mp * (value - prox)) ** 2
                  for value, prox in zip(x_mp, on)]
    selected = {i for i, value in enumerate(abs_x) if value > cutoff}
    ties = [i for i, value in enumerate(abs_x) if value == cutoff]
    selected_ties = k - len(selected)
    # Increasing index breaks gain ties reproducibly; any maximizer gives the
    # same mathematical norm.  At zero, each selected sign maximizes locally.
    order = sorted(ties, key=lambda i: (-(squared_on[i] - squared_off[i]), i))
    selected.update(order[:selected_ties])
    residual_squared = ctx.fsum(squared_on[i] if i in selected else squared_off[i]
                                for i in range(n))
    residual = ctx.sqrt(residual_squared)
    active_count = math.comb(len(ties), selected_ties)
    if cutoff == 0:
        active_count *= 2 ** selected_ties
    feasibility = max(ctx.zero, max(abs_x) - bound)
    decimal = lambda value: ctx.nstr(value, int(precision_digits))
    return {
        "status": "ok",
        "residual": float(residual),
        "R_Lf": float(residual),
        "residual_mp": decimal(residual),
        "residual_squared_mp": decimal(residual_squared),
        "objective": float(theta),
        "objective_mp": decimal(theta),
        "numerator_mp": decimal(numerator),
        "denominator_mp": decimal(denominator),
        "tau_mp": decimal(tau_mp),
        "precision_digits": int(precision_digits),
        "precision_status": "computed_mp%d" % precision_digits,
        "error_bound_certified": False,
        "active_branch_count": active_count,
        "cutoff_abs_mp": decimal(cutoff),
        "cutoff_ties": len(ties),
        "selected_cutoff_ties": selected_ties,
        "strictly_above_cutoff": k - selected_ties,
        "zero_coordinates": sum(value == 0 for value in x_mp),
        "active_set_rule": "strict_equalities_on_stored_endpoint",
        "worst_branch_support": sorted(selected),
        "box_violation_mp": decimal(feasibility),
        "endpoint_modified": False,
        "matrix_shape": [rows, n],
        "matrix_nnz": int(csr.nnz),
        "evaluation_seconds": time.perf_counter() - started,
    }


def evaluate_sparse_mp80(instance, x, tau):
    """Public MP80 entry point for the offline campaign evaluator."""
    return evaluate_sparse_mp(instance, x, tau, precision_digits=80)
