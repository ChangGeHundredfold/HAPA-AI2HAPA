"""Initialization functions extracted unchanged from the original experiment driver."""
import hashlib
import math
from typing import Any
import argparse
import numpy as np
from sparse_recovery.algorithms.hfdca_common import deterministic_positive_initial_x, ensure_positive_denominator
from sparse_recovery.data import derive_trial_seeds, RNG_RULE
from sparse_recovery.model import DenominatorZeroError, denominator_g

def array_sha256(value: np.ndarray) -> str:
    canonical = np.ascontiguousarray(np.asarray(value, dtype="<f8").reshape(-1))
    return hashlib.sha256(canonical.tobytes()).hexdigest()

def build_shared_initial_x(config: dict[str, Any], args: argparse.Namespace, instance, denom_tol: float) -> tuple[np.ndarray, dict[str, Any]]:
    init_cfg = config.get("initialization", {})
    if not isinstance(init_cfg, dict):
        init_cfg = {}
    mode = str(init_cfg.get("mode", "shared_random_dense"))
    if mode not in {"shared_random_dense", "shared_random_sparse"}:
        raise ValueError(f"Unsupported initialization mode {mode!r}")

    derived_seeds = derive_trial_seeds(instance.seed)
    stored_seeds = instance.metadata.get("rng_substreams")
    if isinstance(stored_seeds, dict):
        stored = {key: int(stored_seeds[key]) for key in derived_seeds}
        if stored != derived_seeds:
            raise RuntimeError("Cached RNG substream metadata does not match the trial seed")

    seed_source = str(init_cfg.get("seed_source", "trial_substream"))
    if seed_source != "trial_substream":
        raise ValueError("Formal initialization seed_source must be 'trial_substream'")
    if "seed" in init_cfg:
        raise ValueError(
            "Fixed initialization.seed is incompatible with seed-specific trial initialization; "
            "remove it and use seed_source='trial_substream'"
        )
    seed = int(derived_seeds["init_seed"])

    ensure_positive = bool(init_cfg.get("ensure_positive_denominator", True))
    scale = float(init_cfg.get("scale", 0.1))
    if mode == "shared_random_sparse":
        x0 = deterministic_positive_initial_x(
            instance.n,
            instance.k,
            instance.vartheta,
            seed=seed,
            nonzero_fraction=float(init_cfg.get("nonzero_fraction", 0.1)),
            scale=scale,
        )
    else:
        rng = np.random.default_rng(seed)
        x0 = scale * rng.standard_normal(instance.n)
        if not math.isinf(instance.vartheta):
            x0 = np.clip(x0, -float(instance.vartheta), float(instance.vartheta))
    if ensure_positive:
        try:
            ensure_positive_denominator(x0, instance.gamma, instance.k, denom_tol)
        except DenominatorZeroError:
            x0 = deterministic_positive_initial_x(
                instance.n,
                instance.k,
                instance.vartheta,
                seed=seed,
                scale=scale,
            )
            ensure_positive_denominator(x0, instance.gamma, instance.k, denom_tol)
    metadata = {
        "mode": mode,
        "trial_seed": int(instance.seed),
        "seed_source": seed_source,
        "init_seed": seed,
        "rng_rule": RNG_RULE,
        "nonzero_fraction": float(init_cfg.get("nonzero_fraction", 0.1)),
        "scale": scale,
        "ensure_positive_denominator": ensure_positive,
        "denominator": denominator_g(x0, instance.gamma, instance.k),
        "x0_sha256": array_sha256(x0),
        "x0_sha256_convention": "little-endian float64 C-order payload",
    }
    return x0, metadata
