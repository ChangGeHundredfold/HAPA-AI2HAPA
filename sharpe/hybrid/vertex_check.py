"""One shared simplex-vertex proposal, certified on the original LP/QP.

For p in the scenario simplex, a Lagrangian lower bound is available for
both tau>0 and tau=0. Only its guarded primal-dual gap authorizes return.
The optional single-branch KKT screen can reject a proposal, never accept it.
"""
import math
import numpy as np
from .pure_dual import GapData, gap_bound, project_np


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


def direct_vertex_bound(data,u,ell,tau,q,i):
    """Feasible p=e_i; convex first-order lower bound on its inner minimum."""
    ld=np.longdouble;aa,rr=data.aa,data.rr
    uu,ll=(np.asarray(v,dtype=ld) for v in [u,ell])
    dy=-uu.copy();dy[q]+=1
    b=ll-aa[i];squared=np.sum(dy**2);quad=ld(tau)/2*squared
    upper=np.max(rr-aa[:,q])+ll[q]+quad
    if tau>0:
        grad=b+ld(tau)*dy
        base=rr[i]+b[q]+quad
        correction=grad.min()-grad[q]
        lower=base+correction
    else:
        grad=b
        lower=rr[i]+b.min()
    scale=(data.scale_base+np.max(np.abs(ll))+abs(upper)+abs(lower)+ld(tau)*squared
           +np.max(np.abs(grad))+np.max(np.abs(b))+np.max(np.abs(ld(tau)*dy)))
    guard=64*np.finfo(float).eps*scale+32*np.finfo(ld).eps*(len(u)+len(rr)+1)*scale
    lo,hi=float(lower-guard),float(upper+guard)
    p=np.zeros(len(rr));p[i]=1.
    gap=hi-lo if math.isfinite(lo) and math.isfinite(hi) and lo<=hi else math.inf
    return dict(p=p,lower=lo,upper=hi,gap_upper=gap,roundoff_guard=float(guard),
                bound_kind='roundoff_guarded_vertex_first_order_lagrangian')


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
        bound = direct_vertex_bound(self.gap_data, u, ell, tau, q, i)
        if not math.isfinite(bound['gap_upper']) or not 0 <= bound['gap_upper'] <= target:
            return None
        return y, bound, dict(vertex_index=q, numerator_branch=i)
