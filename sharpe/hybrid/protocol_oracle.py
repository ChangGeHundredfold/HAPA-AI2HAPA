"""Common certified-vertex precheck, then exactly one declared primary backend."""
import math
import time
import numpy as np
from .pure_dual import PureDualOracle
from .vertex_check import VertexCheck


class ProtocolOracle:
    def __init__(self, A, r, *, backend='pairwise', max_iter=100000, inner_seconds=120., vertex_candidates=True):
        if backend not in ['pairwise', 'mosek_lp'] or vertex_candidates is not True:
            raise ValueError('This protocol requires the shared vertex check and a declared primary backend')
        self.backend = backend
        self.vertex = VertexCheck(A, r)
        self.A, self.r = self.vertex.A, self.vertex.r
        self.max_iter = int(max_iter)
        self.inner_seconds = float(inner_seconds)
        self.impl = None
        self.previous_p = None

    def _primary(self):
        if self.impl is None:
            if self.backend == 'pairwise':
                self.impl = PureDualOracle(self.A, self.r, method='pairwise', max_iter=self.max_iter,
                                           max_seconds=self.inner_seconds, warm_start=True, prepared_gap=self.vertex.gap_data)
                if self.previous_p is not None:
                    self.impl.previous_p = self.previous_p.copy()
            else:
                from .primary_lp import PrimaryLP
                self.impl = PrimaryLP(self.A, self.r, max_iter=self.max_iter, inner_seconds=self.inner_seconds)
        return self.impl

    def solve(self, center, linear, tau, target=1e-8, deadline=None):
        start = time.perf_counter()
        if (self.backend == 'pairwise' and tau <= 0) or (self.backend == 'mosek_lp' and tau != 0):
            raise ValueError('Pairwise requires tau>0; the declared LP primary requires tau=0')
        limit = min(start + self.inner_seconds, deadline if deadline is not None else math.inf)
        common = dict(target=float(target), vertex_candidate_checks=1, fallback_calls=0,
                      active_face_solves=0, solver_retries=0, clarabel_calls=0)
        if time.perf_counter() >= limit:
            return np.asarray(center, dtype=float).copy(), dict(common, status='deadline', target_met=False,
                gap_upper=math.inf, iterations=0, backend='vertex_precheck', vertex_candidate_hits=0,
                seconds=time.perf_counter()-start, feasible=False, optimize_calls=0)
        checked = self.vertex.check(center, linear, float(tau), float(target))
        vertex_seconds = time.perf_counter()-start
        if checked is not None:
            y, bound, detail = checked
            timely = time.perf_counter() < limit
            if timely:
                self.previous_p = bound['p'].copy()
                if self.impl is not None and self.backend == 'pairwise':
                    self.impl.previous_p = self.previous_p.copy()
            return y, dict(bound, **common, **detail, status='target_met' if timely else 'deadline',
                target_met=timely, iterations=0, backend='certified_vertex', vertex_candidate_hits=int(timely),
                seconds=time.perf_counter()-start, vertex_seconds=vertex_seconds, feasible=True, optimize_calls=0)
        if time.perf_counter() >= limit:
            return np.asarray(center, dtype=float).copy(), dict(common, status='deadline', target_met=False,
                gap_upper=math.inf, iterations=0, backend='vertex_precheck', vertex_candidate_hits=0,
                seconds=time.perf_counter()-start, vertex_seconds=vertex_seconds, feasible=False, optimize_calls=0)
        setup_start = time.perf_counter()
        primary = self._primary()
        setup_seconds = time.perf_counter()-setup_start
        y, info = primary.solve(center, linear, tau, target, limit)
        info = dict(info)
        if 'p' in info:
            self.previous_p = info['p'].copy()
        info.update(common, vertex_candidate_hits=0, vertex_seconds=vertex_seconds,
                    primary_setup_seconds=setup_seconds, seconds=time.perf_counter()-start)
        if time.perf_counter() >= limit:
            info.update(status='deadline', target_met=False)
        return y, info

    def close(self):
        if self.impl is not None:
            self.impl.close()
