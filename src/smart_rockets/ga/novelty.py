"""Novelty Search (Lehman & Stanley): Belohnung für neuartiges Verhalten statt nur für Qualität.

Hilft in täuschenden Levels (Sackgassen), in denen "näher am Ziel" in die Irre führt.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class NoveltyArchive:
    """Archiv bisher gesehener Verhaltensdeskriptoren (FIFO mit fester Maximalgröße)."""

    def __init__(self, k: int = 10, max_size: int = 500, add_per_generation: int = 3) -> None:
        self.k = k
        self.max_size = max_size
        self.add_per_generation = add_per_generation
        self.entries: list[FloatArray] = []

    def novelty(self, descriptors: FloatArray) -> FloatArray:
        """Mittlerer Abstand zu den ``k`` nächsten Nachbarn in Population und Archiv."""
        pool = descriptors
        if self.entries:
            pool = np.vstack([descriptors, np.stack(self.entries)])
        dist = np.sqrt(((descriptors[:, None, :] - pool[None, :, :]) ** 2).sum(axis=2))
        n = descriptors.shape[0]
        dist[np.arange(n), np.arange(n)] = np.inf
        k = min(self.k, pool.shape[0] - 1)
        if k <= 0:
            return np.zeros(n)
        nearest = np.partition(dist, k - 1, axis=1)[:, :k]
        return np.asarray(nearest.mean(axis=1), dtype=np.float64)

    def update(self, descriptors: FloatArray, novelty: FloatArray) -> None:
        """Fügt die neuartigsten Individuen dieser Generation dem Archiv hinzu."""
        order = np.argsort(-novelty)[: self.add_per_generation]
        for i in order:
            self.entries.append(descriptors[i].copy())
        if len(self.entries) > self.max_size:
            self.entries = self.entries[-self.max_size :]
