"""Strict-active-set MP80 endpoint evaluation; no alternate solver backend."""
import math,time
from fractions import Fraction
import numpy as np
from pure_dual import PureDualOracle

def _mp_simplex(v, mp):
    ordered = sorted(v, reverse=True)
    total = mp.mpf(0); threshold = None
    for k, value in enumerate(ordered, 1):
        total += value
        candidate = (total-1)/k
        if value > candidate:
            threshold = candidate
    return [max(value-threshold, mp.mpf(0)) for value in v]


def _mp_prox(A, r, w, target, mp):
    """Identify an active QP, solve its small Schur system at 80 digits,
    then certify by an independent feasible primal/dual gap.
    """
    m, n = A.shape
    aa = [[mp.mpf(float(v)) for v in row] for row in A]
    rr = [mp.mpf(float(v)) for v in r]
    one = mp.mpf(1); guard = mp.mpf("1e-65")
    def dot(a, b): return mp.fdot(a, b)
    def certify(y, p, backend):
        p = _mp_simplex(p, mp)
        ell = [-dot([aa[i][k] for i in range(m)], p) for k in range(n)]
        yy = _mp_simplex([w[k]-ell[k] for k in range(n)], mp)
        upper = max(rr[i]-dot(aa[i], yy) for i in range(m))+dot([yy[k]-w[k] for k in range(n)], [yy[k]-w[k] for k in range(n)])/2
        lower = dot(p, rr)+dot(ell, yy)+dot([yy[k]-w[k] for k in range(n)], [yy[k]-w[k] for k in range(n)])/2
        scale = 1+abs(upper)+abs(lower)+max(map(abs, w))**2
        gap = max(mp.mpf(0), upper-lower)+guard*scale*(m+n+1)
        err = mp.sqrt(2*gap)
        return yy, dict(prox_error_upper=err, prox_gap_upper=gap, backend=backend,
                        bound_kind="mp80_roundoff_guarded_lagrangian",
                        precision_status="verified" if err <= target else "accuracy_not_met")
    # Exact single-affine piece, including simplex-vertex solutions.
    for i in range(m):
        y = _mp_simplex([w[k]+aa[i][k] for k in range(n)], mp)
        b = rr[i]-dot(aa[i], y)
        if all(rr[j]-dot(aa[j], y) <= b+guard for j in range(m)):
            p = [mp.mpf(int(j == i)) for j in range(m)]
            return certify(y, p, "mp80_single_affine_kkt")
    # Pure pairwise identifies supports for the offline MP80 certificate.
    # This never changes an outer endpoint and is outside algorithm timing.
    warm = PureDualOracle(A, r, method="pairwise", max_iter=100000,
                          max_seconds=30., warm_start=False)
    yf, info = warm.solve(np.asarray([float(v) for v in w]), np.zeros(n), 1., target=1e-10)
    S = list(np.flatnonzero(yf > 1e-8))
    pf = info["p"]
    B = list(np.flatnonzero(pf > 1e-8))
    if not S: S = [int(yf.argmax())]
    if not B: B = [int((r-A@yf).argmax())]
    last = None
    seen = set()
    for attempt in range(100):
        key = (tuple(S), tuple(B))
        if key in seen: break
        seen.add(key)
        ns, nb = len(S), len(B)
        y0 = [w[k]-(mp.fsum(w[q] for q in S)-1)/ns for k in S]
        ac = [[aa[i][k]-mp.fsum(aa[i][q] for q in S)/ns for k in S] for i in B]
        K = mp.matrix(nb+1); rhs = mp.matrix(nb+1, 1)
        for a, i in enumerate(B):
            rhs[a] = rr[i]-dot([aa[i][k] for k in S], y0)
            for b in range(nb): K[a,b] = dot(ac[a], ac[b])
            K[a,nb] = K[nb,a] = 1
        rhs[nb] = 1
        try: sol = mp.lu_solve(K, rhs)
        except (ZeroDivisionError, ValueError): break
        p = [mp.mpf(0)]*m
        for a, i in enumerate(B): p[i] = sol[a]
        y = [mp.mpf(0)]*n
        for a, k in enumerate(S): y[k] = y0[a]+mp.fsum(ac[b][a]*sol[b] for b in range(nb))
        last = certify(y, p, "mp80_active_set_kkt")
        if last[1]["precision_status"] == "verified": return last
        if min(p[i] for i in B) < -guard:
            B.remove(min(B, key=lambda i:p[i])); continue
        if min(y[k] for k in S) < -guard:
            S.remove(min(S, key=lambda k:y[k])); continue
        values = [rr[i]-dot(aa[i], y) for i in range(m)]
        i = max(range(m), key=lambda q:values[q])
        if values[i] > sol[nb]+guard and i not in B:
            B.append(i); B.sort(); continue
        lam = mp.fsum(w[k]+dot([aa[i][k] for i in range(m)],p)-y[k] for k in S)/ns
        reduced = [-w[k]-dot([aa[i][k] for i in range(m)], p)+lam for k in range(n)]
        k = min(range(n), key=lambda q:reduced[q] if q not in S else mp.inf)
        if reduced[k] < -guard and k not in S:
            S.append(k); S.sort(); continue
        break
    if last is None:
        last = certify([mp.mpf(float(v)) for v in yf], [mp.mpf(float(v)) for v in pf], "mp80_unverified_feasible_bound")
    last[1]["precision_status"] = "verified" if last[1]["prox_error_upper"] <= target else "accuracy_not_met"
    last[1]["warm_start_status"] = info["status"]
    return last


def evaluate_endpoint(x, A, r, C, target=1e-11):
    """Strict denominator active set and mp80 prox certificates, off timing.

    Denominator ties are resolved as exact rational arithmetic on the input
    IEEE doubles, rather than a tolerance-expanded active set. Float screening
    only excludes values separated by a conservative dot-product error bound.
    """
    import mpmath as mp
    x, A, r, C = (np.asarray(q, dtype=float) for q in (x, A, r, C))
    started = time.perf_counter()
    if np.min(x) < 0 or abs(math.fsum(x)-1) > 2e-14:
        return dict(precision_status="infeasible_endpoint", R1=None, R1_lower=None, R1_upper=None)
    support = np.flatnonzero(x != 0)
    xx = x[support].astype(np.longdouble)
    vals = np.asarray([xx@c[np.ix_(support,support)].astype(np.longdouble)@xx for c in C])
    scales = np.asarray([np.abs(xx)@np.abs(c[np.ix_(support,support)]).astype(np.longdouble)@np.abs(xx) for c in C])
    guards = 128*np.finfo(np.longdouble).eps*(len(support)+1)**2*(1+scales)
    candidates = np.flatnonzero(vals+guards >= np.max(vals-guards))
    fx = {int(k): Fraction(float(x[k])) for k in support}
    exact = {}
    for j in candidates:
        exact[int(j)] = sum((fx[int(a)]*Fraction(float(C[j,a,b]))*fx[int(b)] for a in support for b in support), Fraction(0))
    maximum = max(exact.values())
    active = [j for j, val in exact.items() if val == maximum]
    if maximum <= 0:
        return dict(precision_status="nonpositive_denominator", R1=None, R1_lower=None, R1_upper=None)
    with mp.workdps(80):
        xm = [mp.mpf(float(v)) for v in x]
        hm = max(mp.mpf(float(r[i]))-mp.fdot([mp.mpf(float(A[i,k])) for k in support], [xm[k] for k in support]) for i in range(len(r)))
        dm = mp.mpf(maximum.numerator)/maximum.denominator
        theta = hm/dm
        rows = []
        for j in active:
            grad = [2*mp.fdot([mp.mpf(float(C[j,k,q])) for q in support], [xm[q] for q in support]) for k in range(len(x))]
            w = [xm[k]+theta*grad[k] for k in range(len(x))]
            prox, info = _mp_prox(A, r, w, mp.mpf(str(target)), mp)
            residual = mp.sqrt(mp.fsum((xm[k]-prox[k])**2 for k in range(len(x))))
            err = info["prox_error_upper"]
            rows.append(dict(index=int(j), residual=float(residual),
                             residual_lower=max(0.,math.nextafter(float(max(mp.mpf(0),residual-err)), -math.inf)),
                             residual_upper=math.nextafter(float(residual+err), math.inf),
                             prox_error_upper=math.nextafter(float(err), math.inf),
                             prox_gap_upper=math.nextafter(float(info["prox_gap_upper"]), math.inf),
                             precision_status=info["precision_status"], backend=info["backend"], bound_kind=info["bound_kind"]))
        lower = max(v["residual_lower"] for v in rows)
        upper = max(v["residual_upper"] for v in rows)
        status = "verified" if all(v["precision_status"] == "verified" for v in rows) else "accuracy_not_met"
        return dict(objective=float(theta), R1=(lower+upper)/2, R1_lower=lower, R1_upper=upper,
                    R1_interval=[lower,upper], precision_status=status, precision_digits=80,
                    prox_absolute_error_target=target, strict_active_indices=active,
                    active_denominator_count=len(active), active_set_rule="exact_dyadic_equality_after_guarded_screening",
                    support_size=int(np.sum(x > 1e-8)), simplex_violation=float(abs(math.fsum(x)-1)+np.maximum(-x,0).sum()),
                    residual_details=rows, evaluation_seconds=time.perf_counter()-started)
