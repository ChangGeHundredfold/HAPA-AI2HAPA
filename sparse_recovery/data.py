from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import io, sparse

from .common import MatrixLike, SparseRecoveryInstance


DATASET_MAP = {
    "e2006tfidf": ("E2006_5000_10000.mat", "x"),
    "e2006": ("E2006_5000_10000.mat", "x"),
    "news20": ("news20.mat", "x"),
    "sector": ("sector_train.mat", "x"),
    "TDT2": ("TDT2.mat", "fea"),
    "tdt2": ("TDT2.mat", "fea"),
}

Y_RULE = "G @ x_true + noise_level * norm(G @ x_true) * zeta / norm(zeta)"
MATRIX_NORMALIZATION_RULE = "nonzero columns scaled to l2 norm 1/sqrt(n), giving Frobenius norm 1"
RNG_RULE = "numpy.SeedSequence(trial_seed).spawn(data, signal, noise, init)"
DATA_PROTOCOL_VERSION = "column_equal_fro1_rng_substreams_v1"
RNG_STREAM_NAMES = ("data_seed", "signal_seed", "noise_seed", "init_seed")


@dataclass
class SparseRecoveryDataConfig:
    dataset: str
    m: int
    n: int
    k: int = 100
    gamma: float | None = None
    vartheta: float = np.inf
    noise_level: float = 0.1
    seed: int = 0
    data_root: Path = Path("code/data")
    processed_root: Path = Path("data_processed/sparse_recovery")
    force: bool = False

    def gamma_value(self) -> float:
        if self.gamma is not None:
            return float(self.gamma)
        return 0.1 / float(self.m)

    def processed_path(self) -> Path:
        return Path(self.processed_root) / f"{self.dataset}-{self.m}-{self.n}" / f"trial_{self.seed}.npz"


def _matrix_to_float(mat: Any) -> MatrixLike:
    if sparse.issparse(mat):
        return mat.astype(float, copy=False)
    return np.asarray(mat, dtype=float)


def _load_mat_dataset(dataset: str, data_root: Path) -> tuple[MatrixLike, str, str]:
    if dataset not in DATASET_MAP:
        known = ", ".join(sorted(DATASET_MAP))
        raise ValueError(f"Unknown dataset {dataset!r}; expected one of: {known}, or 'synthetic'")
    filename, variable = DATASET_MAP[dataset]
    path = Path(data_root) / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing MATLAB data file {path}. Run scripts/prepare_sparse_recovery_data.py or place the file under code/data/."
        )
    mat = io.loadmat(path)
    if variable not in mat:
        raise KeyError(f"Variable {variable!r} not found in {path}")
    return _matrix_to_float(mat[variable]), filename, variable


def _fro_norm(G: MatrixLike) -> float:
    if sparse.issparse(G):
        return float(sparse.linalg.norm(G))
    return float(np.linalg.norm(G, "fro"))


def derive_trial_seeds(trial_seed: int) -> dict[str, int]:
    """Derive stable, independent RNG substream seeds from one trial seed."""

    children = np.random.SeedSequence(int(trial_seed)).spawn(len(RNG_STREAM_NAMES))
    return {
        name: int(child.generate_state(1, dtype=np.uint64)[0])
        for name, child in zip(RNG_STREAM_NAMES, children, strict=True)
    }


def _axis_nonzero_mask(A: MatrixLike, axis: int) -> np.ndarray:
    if sparse.issparse(A):
        return np.asarray(A.getnnz(axis=axis)).reshape(-1) > 0
    return np.any(np.asarray(A) != 0.0, axis=axis)


def _column_l2_norms(G: MatrixLike) -> np.ndarray:
    if sparse.issparse(G):
        squared = np.asarray(G.multiply(G).sum(axis=0), dtype=float).reshape(-1)
    else:
        squared = np.sum(np.asarray(G, dtype=float) ** 2, axis=0)
    return np.sqrt(np.maximum(squared, 0.0))


def _normalize_columns_equal_frobenius(G: MatrixLike) -> MatrixLike:
    """Scale every nonzero column to 1/sqrt(n), hence ||G||_F = 1."""

    n = int(G.shape[1])
    if n <= 0:
        raise ValueError("Design matrix must have at least one column")
    norms = _column_l2_norms(G)
    zero_columns = np.flatnonzero(norms <= 0.0)
    if zero_columns.size:
        raise ValueError(
            "Cannot column-normalize a design matrix with zero columns; "
            f"found {zero_columns.size} zero columns"
        )
    scales = (1.0 / np.sqrt(float(n))) / norms
    if sparse.issparse(G):
        normalized: MatrixLike = G.multiply(scales).tocsr()
    else:
        normalized = np.asarray(G, dtype=float) * scales[np.newaxis, :]
    normalized_norms = _column_l2_norms(normalized)
    target = 1.0 / np.sqrt(float(n))
    if not np.allclose(normalized_norms, target, rtol=1e-12, atol=1e-15):
        raise RuntimeError("Column normalization failed its numerical postcondition")
    if not np.isclose(_fro_norm(normalized), 1.0, rtol=1e-12, atol=1e-15):
        raise RuntimeError("Frobenius normalization failed its numerical postcondition")
    return normalized


def _take_rows_cols(A: MatrixLike, row_idx: np.ndarray, col_idx: np.ndarray) -> MatrixLike:
    if sparse.issparse(A):
        return A[row_idx, :][:, col_idx].tocsr()
    return np.asarray(A[np.ix_(row_idx, col_idx)], dtype=float)


def _select_and_normalize(
    A: MatrixLike,
    m: int,
    n: int,
    rng: np.random.Generator,
) -> tuple[MatrixLike, np.ndarray, np.ndarray]:
    if A.shape[0] < m or A.shape[1] < n:
        raise ValueError(f"Requested shape {(m, n)} exceeds source matrix shape {A.shape}")

    nonzero_rows = np.flatnonzero(_axis_nonzero_mask(A, axis=1))
    if nonzero_rows.size < m:
        raise ValueError(
            f"Source matrix has only {nonzero_rows.size} nonzero rows, fewer than requested m={m}"
        )

    for _ in range(50):
        row_idx = rng.permutation(nonzero_rows)[:m]
        row_slice = A[row_idx, :]
        eligible_columns = np.flatnonzero(_axis_nonzero_mask(row_slice, axis=0))
        if eligible_columns.size < n:
            continue
        col_idx = rng.permutation(eligible_columns)[:n]
        G = _take_rows_cols(A, row_idx, col_idx)
        return (
            _normalize_columns_equal_frobenius(G),
            row_idx.astype(int),
            col_idx.astype(int),
        )
    raise ValueError(
        "Could not select enough columns that are nonzero on the sampled rows "
        "after 50 deterministic retries"
    )


# Backward-compatible private alias. The formal Python protocol intentionally
# no longer matches the upstream MATLAB routine's Frobenius-only normalization.
_matlab_style_select_and_normalize = _select_and_normalize


def _make_signal_and_y(
    G: np.ndarray | sparse.spmatrix,
    n: int,
    k: int,
    gamma: float,
    vartheta: float,
    noise_level: float,
    seed: int,
    dataset_name: str,
    dataset_type: str,
    signal_rng: np.random.Generator,
    noise_rng: np.random.Generator,
    rng_seeds: dict[str, int],
    metadata: dict[str, Any],
) -> SparseRecoveryInstance:
    support_size = min(int(k), int(n))
    support = signal_rng.permutation(n)[:support_size].astype(int)
    x_true = np.zeros(n, dtype=float)
    x_true[support] = signal_rng.standard_normal(support_size)
    signal = np.asarray(G @ x_true, dtype=float).reshape(-1)
    zeta = noise_rng.standard_normal(G.shape[0])
    zeta_norm = float(np.linalg.norm(zeta))
    if zeta_norm == 0.0:
        raise RuntimeError("Sampled Gaussian noise vector has zero Euclidean norm")
    y = signal + float(noise_level) * float(np.linalg.norm(signal)) * zeta / zeta_norm
    metadata = dict(metadata)
    metadata.update(
        {
            "noise_level": float(noise_level),
            "support_size": int(support_size),
            "requested_k": int(k),
            "seed": int(seed),
            "trial_seed": int(seed),
            "y_rule": Y_RULE,
            "noise_normalization": "unit_l2_gaussian_direction",
            "data_protocol_version": DATA_PROTOCOL_VERSION,
            "matrix_normalization_rule": MATRIX_NORMALIZATION_RULE,
            "rng_rule": RNG_RULE,
            "rng_substreams": {key: int(value) for key, value in rng_seeds.items()},
        }
    )
    return SparseRecoveryInstance(
        G=G,
        y=y,
        x_true=x_true,
        support=support,
        m=G.shape[0],
        n=n,
        k=k,
        gamma=gamma,
        vartheta=vartheta,
        seed=seed,
        dataset_name=dataset_name,
        dataset_type=dataset_type,
        metadata=metadata,
    )


def generate_synthetic_sparse_recovery(
    m: int,
    n: int,
    k: int,
    noise_level: float = 0.1,
    seed: int = 0,
    gamma: float | None = None,
    vartheta: float = np.inf,
    sparse_density: float | None = None,
) -> SparseRecoveryInstance:
    rng_seeds = derive_trial_seeds(seed)
    data_rng = np.random.default_rng(rng_seeds["data_seed"])
    signal_rng = np.random.default_rng(rng_seeds["signal_seed"])
    noise_rng = np.random.default_rng(rng_seeds["noise_seed"])
    if sparse_density is None:
        G = _normalize_columns_equal_frobenius(data_rng.standard_normal((m, n)))
    else:
        G = None
        for _ in range(50):
            candidate = sparse.random(
                m,
                n,
                density=sparse_density,
                random_state=data_rng,
                format="csr",
                data_rvs=data_rng.standard_normal,
            )
            if np.all(_column_l2_norms(candidate) > 0.0):
                G = _normalize_columns_equal_frobenius(candidate)
                break
        if G is None:
            raise ValueError("Synthetic sparse generator produced zero columns after 50 deterministic retries")
    return _make_signal_and_y(
        G=G,
        n=n,
        k=k,
        gamma=0.1 / float(m) if gamma is None else float(gamma),
        vartheta=vartheta,
        noise_level=noise_level,
        seed=seed,
        dataset_name="synthetic",
        dataset_type="synthetic",
        signal_rng=signal_rng,
        noise_rng=noise_rng,
        rng_seeds=rng_seeds,
        metadata={
            "generator": "standard_normal_column_equal_fro_normalized",
            "sparse_density": sparse_density,
            "normalization": MATRIX_NORMALIZATION_RULE,
        },
    )


def load_or_generate_sparse_recovery_instance(config: SparseRecoveryDataConfig) -> SparseRecoveryInstance:
    path = config.processed_path()
    if path.exists() and not config.force:
        inst = load_instance_npz(path)
        cache_matches = (
            inst.metadata.get("y_rule") == Y_RULE
            and inst.metadata.get("data_protocol_version") == DATA_PROTOCOL_VERSION
            and inst.metadata.get("matrix_normalization_rule") == MATRIX_NORMALIZATION_RULE
            and inst.metadata.get("rng_rule") == RNG_RULE
            and np.isclose(float(inst.metadata.get("noise_level", np.nan)), float(config.noise_level))
            and inst.m == int(config.m)
            and inst.n == int(config.n)
            and inst.k == int(config.k)
            and inst.seed == int(config.seed)
            and inst.dataset_name == config.dataset
        )
        if cache_matches:
            inst.gamma = config.gamma_value()
            inst.vartheta = float(config.vartheta)
            inst.metadata["gamma"] = inst.gamma
            inst.metadata["vartheta"] = inst.vartheta
            return inst
    if config.dataset == "synthetic":
        inst = generate_synthetic_sparse_recovery(
            config.m,
            config.n,
            config.k,
            noise_level=config.noise_level,
            seed=config.seed,
            gamma=config.gamma_value(),
            vartheta=config.vartheta,
        )
    else:
        rng_seeds = derive_trial_seeds(config.seed)
        data_rng = np.random.default_rng(rng_seeds["data_seed"])
        signal_rng = np.random.default_rng(rng_seeds["signal_seed"])
        noise_rng = np.random.default_rng(rng_seeds["noise_seed"])
        source, filename, variable = _load_mat_dataset(config.dataset, Path(config.data_root))
        G, row_idx, col_idx = _select_and_normalize(source, config.m, config.n, data_rng)
        inst = _make_signal_and_y(
            G=G,
            n=config.n,
            k=config.k,
            gamma=config.gamma_value(),
            vartheta=config.vartheta,
            noise_level=config.noise_level,
            seed=config.seed,
            dataset_name=config.dataset,
            dataset_type="matlab_mat",
            signal_rng=signal_rng,
            noise_rng=noise_rng,
            rng_seeds=rng_seeds,
            metadata={
                "matlab_data_file": filename,
                "matlab_variable": variable,
                "row_indices": row_idx.tolist(),
                "column_indices": col_idx.tolist(),
                "normalization": MATRIX_NORMALIZATION_RULE,
                "column_norm_target": 1.0 / np.sqrt(float(config.n)),
                "frobenius_norm_target": 1.0,
            },
        )
    save_instance_npz(inst, path)
    return inst


def save_instance_npz(instance: SparseRecoveryInstance, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps(instance.metadata_dict(), sort_keys=True)
    if sparse.issparse(instance.G):
        G = instance.G.tocsr()
        np.savez_compressed(
            path,
            G_is_sparse=np.array(True),
            G_data=G.data,
            G_indices=G.indices,
            G_indptr=G.indptr,
            G_shape=np.array(G.shape),
            y=instance.y,
            x_true=instance.x_true,
            support=instance.support,
            metadata=np.array(metadata),
        )
    else:
        np.savez_compressed(
            path,
            G_is_sparse=np.array(False),
            G=np.asarray(instance.G, dtype=float),
            y=instance.y,
            x_true=instance.x_true,
            support=instance.support,
            metadata=np.array(metadata),
        )


def load_instance_npz(path: Path) -> SparseRecoveryInstance:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        if bool(data["G_is_sparse"]):
            shape = tuple(int(v) for v in data["G_shape"])
            G = sparse.csr_matrix((data["G_data"], data["G_indices"], data["G_indptr"]), shape=shape)
        else:
            G = np.asarray(data["G"], dtype=float)
        return SparseRecoveryInstance(
            G=G,
            y=np.asarray(data["y"], dtype=float),
            x_true=np.asarray(data["x_true"], dtype=float),
            support=np.asarray(data["support"], dtype=int),
            m=int(metadata["m"]),
            n=int(metadata["n"]),
            k=int(metadata["k"]),
            gamma=float(metadata["gamma"]),
            vartheta=float(metadata["vartheta"]),
            seed=int(metadata["seed"]),
            dataset_name=str(metadata["dataset_name"]),
            dataset_type=str(metadata["dataset_type"]),
            metadata=metadata,
        )


def load_libsvm_matrix(path: Path, m: int | None = None, n: int | None = None) -> sparse.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    max_col = -1
    with Path(path).open("r", encoding="utf-8") as handle:
        for row, line in enumerate(handle):
            parts = line.strip().split()
            if not parts:
                continue
            for item in parts[1:]:
                col_s, val_s = item.split(":", 1)
                col = int(col_s) - 1
                rows.append(row)
                cols.append(col)
                vals.append(float(val_s))
                max_col = max(max_col, col)
    n_rows = row + 1 if "row" in locals() else 0
    shape = (m or n_rows, n or (max_col + 1))
    return sparse.csr_matrix((vals, (rows, cols)), shape=shape)
