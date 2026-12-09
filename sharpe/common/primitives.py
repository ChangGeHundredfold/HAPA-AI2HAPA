"""Unchanged mathematical primitives from the frozen Sharpe S-FSPS snapshot."""
import numpy as np


def make_instance(n: int, m1: int, m2: int, seed: int = 0):
    """Return A,r,C,x0 using the prior seed-0 random generation convention."""
    if any(int(v) != v or v <= 0 for v in (n, m1, m2)):
        raise ValueError("n, m1, and m2 must be positive integers")
    rng = np.random.default_rng(seed)
    A = rng.uniform(size=(m1, n))
    r = A.max(axis=1) + 0.05
    C = []
    for _ in range(m2):
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        ev = rng.uniform(1e-3, 1.001, n)
        M = (Q * ev) @ Q.T
        C.append((M + M.T) / 2)
    return A, r, np.asarray(C), np.full(n, 1.0 / n)


def quads(x, C):
    """Preserve the prior reproduction's quadratic-form evaluation order."""
    return np.einsum("mij,j->mi", C, x, optimize=False) @ x


def project_simplex(v):
    """Euclidean projection onto {x>=0, sum(x)=1}, without a QP solver."""
    u = np.sort(v)[::-1]
    c = np.cumsum(u) - 1
    k = np.flatnonzero(u - c / np.arange(1, len(v) + 1) > 0)[-1]
    return np.maximum(v - c[k] / (k + 1), 0)


def prox_linf_modified(v, r, gamma, reg):
    """prox_{gamma g}(v), g(w)=||r-w||_inf+(reg/2)||w||^2."""
    kappa = 1 + gamma * reg
    center = v / kappa
    d = np.abs(center - r)
    radius = gamma / kappa
    if d.sum() <= radius:
        threshold = 0.0
    else:
        u = np.sort(d)[::-1]
        c = np.cumsum(u) - radius
        k = np.flatnonzero(u - c / np.arange(1, len(v) + 1) > 0)[-1]
        threshold = c[k] / (k + 1)
    return np.clip(center, r - threshold, r + threshold)
