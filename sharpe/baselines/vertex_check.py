"""One shared simplex-vertex proposal, certified on the original LP/QP.

For p in the scenario simplex, a Lagrangian lower bound is available for
both tau>0 and tau=0. Only its guarded primal-dual gap authorizes return.
The optional single-branch KKT screen can reject a proposal, never accept it.
"""
import math
import numpy as np
from pure_dual import GapData, gap_bound, project_np


def lp_bound(A, r, y, ell, p):
    p = project_np(p)
    aa, rr, yy, ll, pp = (np.asarray(v, dtype=np.longdouble) for v in [A, r, y, ell, p])
    b = ll - aa.T @ pp
    lower = pp @ rr + b.min()
    upper = np.max(rr - aa @ yy) + ll @ yy
    scale = 1 + np.max(np.abs(aa)) + np.max(np.abs(rr)) + np.max(np.abs(ll)) + abs(lower) + abs(upper)
    guard = (64 * np.finfo(float).eps + 32 * np.finfo(np.longdouble).eps * (len(y) + len(p) + 1)) * scale
    lo, hi = float(lower - guard), float(upper + guard)
    return dict(p=p, lower=lo, upper=hi, gap_upper=max(0., hi-lo), roundoff_guard=float(guard),
                bound_kind='roundoff_guarded_vertex_LP_lagrangian')


class VertexCheck:
    def __init__(self, A, r):
        self.gap_data = GapData(A, r)
        self.A, self.r = self.gap_data.A, self.gap_data.r
        self.m, self.n = self.A.shape
        values = self.r[:, None] - self.A
        self.values = np.max(values, axis=0)
        self.branches = np.argmax(values, axis=0)

    def check(self, center, linear, tau, target):
        u, ell = np.asarray(center, dtype=float), np.asarray(linear, dtype=float)
        if u.shape != (self.n,) or ell.shape != (self.n,) or not np.all(np.isfinite(u)) or not np.all(np.isfinite(ell)):
            raise ValueError('Invalid vertex-check vectors')
        if not math.isfinite(tau) or tau < 0 or not math.isfinite(target) or target <= 0:
            raise ValueError('Require finite tau>=0 and target>0')
        # The omitted tau*||u||^2/2 is identical for all vertex scores.
        scores = self.values + ell + .5 * tau * (1 - 2*u)
        q = int(np.argmin(scores))
        i = int(self.branches[q])
        y = np.zeros(self.n)
        y[q] = 1.
        grad = ell - self.A[i] + tau * (y-u)
        guard = 64*np.finfo(float).eps*(1+np.max(np.abs(grad)))
        if np.any(grad-grad[q] < -guard):
            return None
        p = np.zeros(self.m)
        p[i] = 1.
        bound = gap_bound(self.A, self.r, y, u, ell, tau, p, prepared=self.gap_data) if tau > 0 else lp_bound(self.A, self.r, y, ell, p)
        if not math.isfinite(bound['gap_upper']) or not 0 <= bound['gap_upper'] <= target:
            return None
        return y, bound, dict(vertex_index=q, numerator_branch=i)
