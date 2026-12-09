from __future__ import annotations

from typing import Any

import numpy as np

from sparse_recovery.common import AlgoResult, AlgorithmParams, SparseRecoveryInstance


def run_algorithm(
    algorithm: str,
    instance: SparseRecoveryInstance,
    params: dict[str, Any] | AlgorithmParams | None = None,
    x0: np.ndarray | None = None,
    seed: int = 0,
) -> AlgoResult:
    if algorithm == "dpa":
        from .dpa import run_algorithm as run

        return run(instance, params, x0, seed)
    if algorithm == "pgsa":
        from .pgsa import run_algorithm as run

        return run(instance, params, x0, seed)
    if algorithm == "pgsa_be":
        from .pgsa_be import run_algorithm as run

        return run(instance, params, x0, seed)
    if algorithm == "enhanced_epsa":
        from .enhanced_epsa import run_algorithm as run

        return run(instance, params, x0, seed)
    if algorithm == "s_fsps_nls":
        from .s_fsps_nls import run_algorithm as run

        return run(instance, params, x0, seed)
    if algorithm == "qtpa":
        from .qtpa import run_algorithm as run

        return run(instance, params, x0, seed)
    if algorithm == "pcd_strict":
        from .pcd import run_pcd_strict

        return run_pcd_strict(instance, params, x0, seed)
    if algorithm == "pcd_new":
        from .pcd_new import run_algorithm as run

        return run(instance, params, x0, seed)
    if algorithm == "pcd_matlab_compat":
        from .pcd import run_pcd_matlab_compat

        return run_pcd_matlab_compat(instance, params, x0, seed)
    if algorithm == "hapa":
        from .hapa import run_algorithm as run

        return run(instance, params, x0, seed)
    if algorithm == "hfdca":
        from .hfdca import run_algorithm as run

        return run(instance, params, x0, seed)
    if algorithm == "aii_hapa":
        from .aii_hapa import run_algorithm as run

        return run(instance, params, x0, seed)
    if algorithm == "ni_hfdca_ls":
        from .ni_hfdca_ls import run_algorithm as run

        return run(instance, params, x0, seed)
    raise ValueError(f"Unknown sparse recovery algorithm: {algorithm}")


__all__ = ["run_algorithm"]
