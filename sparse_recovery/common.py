from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


MatrixLike = np.ndarray | sparse.spmatrix
SPECTRAL_NORM_RULE = (
    "dense numpy.linalg.svd; sparse scipy.sparse.linalg.svds "
    "with k=1, solver=arpack, tol=0, deterministic local v0 seed=0"
)


@dataclass
class SparseRecoveryInstance:
    G: MatrixLike
    y: np.ndarray
    x_true: np.ndarray
    support: np.ndarray
    m: int
    n: int
    k: int
    gamma: float
    vartheta: float
    seed: int
    dataset_name: str
    dataset_type: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.y = np.asarray(self.y, dtype=float).reshape(-1)
        self.x_true = np.asarray(self.x_true, dtype=float).reshape(-1)
        self.support = np.asarray(self.support, dtype=int).reshape(-1)
        self.m = int(self.m)
        self.n = int(self.n)
        self.k = int(self.k)
        self.gamma = float(self.gamma)
        self.vartheta = float(self.vartheta)
        self.seed = int(self.seed)

    def metadata_dict(self) -> dict[str, Any]:
        out = dict(self.metadata)
        out.update(
            {
                "dataset_name": self.dataset_name,
                "dataset_type": self.dataset_type,
                "m": self.m,
                "n": self.n,
                "k": self.k,
                "gamma": self.gamma,
                "vartheta": self.vartheta,
                "seed": self.seed,
            }
        )
        return out


@dataclass
class AlgorithmParams:
    theta: float = 1e-6
    epsilon: float = 1e-10
    window_v: int = 500
    time_limit_sec: float = 100.0
    max_iter: int = 1000
    coordinate_rule: str = "cyclic"
    inner_iter: int = 30
    lipschitz: float | None = None
    matlab_coord_regularization: float = 1e-5
    denom_tol: float = 1e-14
    enable_window_stopping: bool = True
    absolute_deadline: float | None = None

    @classmethod
    def from_mapping(cls, params: dict[str, Any] | None) -> "AlgorithmParams":
        if params is None:
            return cls()
        allowed = {field.name for field in cls.__dataclass_fields__.values()}
        filtered = {key: value for key, value in params.items() if key in allowed}
        return cls(**filtered)


@dataclass
class AlgoResult:
    x_final: np.ndarray
    objective_final: float
    status: str
    stop_reason: str
    n_iter: int
    runtime_sec: float
    history: pd.DataFrame
    extra: dict[str, Any] = field(default_factory=dict)


def as_dense_array(G: MatrixLike) -> np.ndarray:
    if sparse.issparse(G):
        return G.toarray()
    return np.asarray(G, dtype=float)


def matvec(G: MatrixLike, x: np.ndarray) -> np.ndarray:
    return np.asarray(G @ x, dtype=float).reshape(-1)


def rmatvec(G: MatrixLike, y: np.ndarray) -> np.ndarray:
    return np.asarray(G.T @ y, dtype=float).reshape(-1)


def soft_threshold(x: np.ndarray, threshold: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.maximum(0.0, np.abs(x) - float(threshold))


def spectral_norm_squared(G: MatrixLike) -> float:
    if sparse.issparse(G):
        from scipy.sparse.linalg import svds

        try:
            min_dimension = min(int(G.shape[0]), int(G.shape[1]))
            if min_dimension == 0:
                return 0.0
            v0 = np.random.default_rng(0).standard_normal(min_dimension)
            v0 /= np.linalg.norm(v0)
            sigma = svds(
                G,
                k=1,
                solver="arpack",
                tol=0.0,
                v0=v0,
                return_singular_vectors=False,
            )[0]
            return float(sigma * sigma)
        except Exception:
            G = G.toarray()
    arr = np.asarray(G, dtype=float)
    if arr.size == 0:
        return 0.0
    sigma = np.linalg.svd(arr, compute_uv=False)[0]
    return float(sigma * sigma)


def history_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    columns = [
        "iter",
        "time_sec",
        "objective",
        "numerator",
        "denominator",
        "rel_decrease",
        "step_norm",
        "status_detail",
    ]
    optional = sorted({key for row in rows for key in row.keys()} - set(columns))
    return pd.DataFrame(rows, columns=columns + optional)
