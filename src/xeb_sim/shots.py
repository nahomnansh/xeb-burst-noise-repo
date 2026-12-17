"""Finite-shot XEB estimation from sampled bitstring counts."""

from __future__ import annotations

import numpy as np


def sample_counts(p_noisy: np.ndarray, shots: int, replicates: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``replicates`` independent experiments of ``shots`` bitstrings; returns counts (R, 2^n)."""
    p = np.asarray(p_noisy, dtype=float)
    if shots < 1 or replicates < 1 or p.min() < -1e-12 or abs(p.sum() - 1.0) > 1e-8:
        raise ValueError("need shots, replicates >= 1 and a normalized distribution")
    return rng.multinomial(shots, np.clip(p, 0, None) / p.clip(0, None).sum(), size=replicates)


def sampled_xeb(p_ideal: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Normalized linear-XEB estimate from counts (..., 2^n):
    (N * mean_s p_ideal(x_s) - 1) / (N * sum(p_ideal^2) - 1). Unbiased for xeb_exact."""
    p = np.asarray(p_ideal, dtype=float)
    counts = np.asarray(counts, dtype=float)
    N = p.size
    if counts.shape[-1] != N:
        raise ValueError("counts must have 2^n entries on the last axis")
    shots = counts.sum(axis=-1)
    if np.any(shots < 1):
        raise ValueError("no shots")
    denom = N * np.sum(p ** 2) - 1.0
    if denom <= 0:
        raise ValueError("ideal distribution is uniform; XEB undefined")
    return (N * (counts @ p) / shots - 1.0) / denom
