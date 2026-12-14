"""Statistik für die Pipeline: Bootstrap-Konfidenzintervalle und Vergleichstests."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def bootstrap_ci(
    values: FloatArray, confidence: float = 0.95, resamples: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Median und Bootstrap-Konfidenzintervall (Perzentil-Methode)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, arr.size, size=(resamples, arr.size))
    medians = np.median(arr[idx], axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(medians, [alpha, 1.0 - alpha])
    return float(np.median(arr)), float(low), float(high)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson-Intervall für eine Erfolgsquote (z. B. Landequote auf dem Test-Set)."""
    if total == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return float(p), float(centre - half), float(centre + half)
