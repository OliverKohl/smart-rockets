"""MAP-Elites (Mouret & Clune): Archiv der besten Lösung je Verhaltenszelle.

Die Zellen werden über die ersten beiden Deskriptoren aufgespannt (Flugzeit-Anteil und
Kapsel-Anteil, jeweils in [0, 1]). Das Ergebnis ist eine Sammlung unterschiedlicher
Spielstile (schnell, sicher, kapselsammelnd, ...).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class MapElitesArchive:
    """Gitterarchiv mit ``bins`` x ``bins`` Zellen."""

    def __init__(self, genome_length: int, bins: int = 8) -> None:
        self.bins = bins
        self.fitness = np.full((bins, bins), -np.inf)
        self.genomes = np.zeros((bins, bins, genome_length))

    def _cells(self, descriptors: FloatArray) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        scaled = np.clip(descriptors[:, :2], 0.0, 1.0 - 1e-9) * self.bins
        cells = scaled.astype(np.int64)
        return cells[:, 0], cells[:, 1]

    def update(self, genomes: FloatArray, fitness: FloatArray, descriptors: FloatArray) -> int:
        """Trägt Individuen ein, die ihre Zelle verbessern. Gibt die Zahl der Änderungen zurück."""
        changed = 0
        cx, cy = self._cells(descriptors)
        for i in range(genomes.shape[0]):
            if fitness[i] > self.fitness[cx[i], cy[i]]:
                self.fitness[cx[i], cy[i]] = fitness[i]
                self.genomes[cx[i], cy[i]] = genomes[i]
                changed += 1
        return changed

    @property
    def filled(self) -> int:
        return int(np.isfinite(self.fitness).sum())

    @property
    def coverage(self) -> float:
        return self.filled / float(self.bins * self.bins)

    def sample(self, count: int, rng: np.random.Generator) -> FloatArray:
        """Zufällige Elite-Genome aus belegten Zellen (leer, wenn das Archiv leer ist)."""
        cells = np.argwhere(np.isfinite(self.fitness))
        if cells.shape[0] == 0:
            return np.zeros((0, self.genomes.shape[2]))
        pick = cells[rng.integers(0, cells.shape[0], size=count)]
        return np.asarray(self.genomes[pick[:, 0], pick[:, 1]].copy())
