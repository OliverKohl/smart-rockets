"""Schnittstelle zwischen genetischem Algorithmus und Simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass
class EvalResult:
    """Ergebnis der Bewertung einer ganzen Population.

    fitness:      (n,) Fitness je Individuum (größer ist besser).
    descriptors:  (n, 4) Verhaltensdeskriptoren in etwa [0, 1]; die ersten beiden sind
                  Flugzeit-Anteil und Kapsel-Anteil (Achsen des MAP-Elites-Archivs).
    success:      (n,) Anteil erfolgreicher Landungen (0..1) über die verwendeten Levels.
    extras:       beliebige skalare Kennzahlen (z. B. Schwierigkeit, Horizont).
    """

    fitness: FloatArray
    descriptors: FloatArray
    success: FloatArray
    extras: dict[str, float] = field(default_factory=dict)


class EvalSession(Protocol):
    """Schrittweise Bewertung (für den Viewer, der den Flug live zeigt)."""

    @property
    def finished(self) -> bool: ...

    def advance(self, ticks: int) -> None: ...

    def result(self) -> EvalResult: ...


class Evaluator(Protocol):
    """Bewertet Genom-Matrizen. ``evaluate`` ist die schnelle, nicht-visuelle Variante."""

    def begin(self, genomes: FloatArray, generation: int) -> EvalSession: ...

    def evaluate(self, genomes: FloatArray, generation: int) -> EvalResult: ...

    def on_generation_end(self, generation: int, result: EvalResult) -> None: ...


def run_session_to_end(session: EvalSession, chunk: int = 600) -> EvalResult:
    """Treibt eine Session bis zum Ende und gibt das Ergebnis zurück."""
    while not session.finished:
        session.advance(chunk)
    return session.result()
