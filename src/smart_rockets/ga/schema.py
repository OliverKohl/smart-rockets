"""Gen, Genom und Schema.

Begriffe (für dieses Projekt):

* **Gen** - die kleinste vererbbare Einheit. Ein Gen hat eine feste Position (Locus) im
  Genom, einen Namen und einen erlaubten Wertebereich. Der konkrete Wert an dieser Stelle
  heißt Allel, z. B. "Gen ``att_kp`` liegt in [1, 10] und hat bei Individuum 17 den Wert 4.2".
* **Genom** - die vollständige, geordnete Folge aller Gene eines Individuums (Genotyp),
  also der Bauplan. Technisch ein ``numpy``-Vektor fester Länge; eine Population ist eine
  Matrix (Individuen x Gene).
* **Phänotyp** - das, was aus dem Genom *entsteht*: das konkrete Flugverhalten in der
  Simulation. Bewertet (Fitness) wird immer der Phänotyp, vererbt wird immer das Genom.
* **Schema** - die Beschreibung aller Gene (Namen, Grenzen, ganzzahlig ja/nein). Es ist für
  alle Individuen einer Population identisch.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class GeneSpec:
    """Beschreibung eines einzelnen Gens.

    ``init_low``/``init_high`` begrenzen optional den Bereich der Zufalls-Initialisierung
    (innerhalb von ``low``/``high``), z. B. um sinnvolle Startpopulationen zu erhalten.
    """

    name: str
    low: float
    high: float
    integer: bool = False
    init_low: float | None = None
    init_high: float | None = None


@dataclass(frozen=True)
class GenomeSchema:
    """Geordnete Liste aller Gene eines Genoms."""

    name: str
    genes: tuple[GeneSpec, ...]
    lows: FloatArray = field(init=False, repr=False, compare=False)
    highs: FloatArray = field(init=False, repr=False, compare=False)
    init_lows: FloatArray = field(init=False, repr=False, compare=False)
    init_highs: FloatArray = field(init=False, repr=False, compare=False)
    integer_mask: NDArray[np.bool_] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        f = np.float64
        object.__setattr__(self, "lows", np.array([g.low for g in self.genes], dtype=f))
        object.__setattr__(self, "highs", np.array([g.high for g in self.genes], dtype=f))
        object.__setattr__(
            self,
            "init_lows",
            np.array([g.low if g.init_low is None else g.init_low for g in self.genes], dtype=f),
        )
        object.__setattr__(
            self,
            "init_highs",
            np.array([g.high if g.init_high is None else g.init_high for g in self.genes], dtype=f),
        )
        object.__setattr__(
            self, "integer_mask", np.array([g.integer for g in self.genes], dtype=np.bool_)
        )

    @property
    def length(self) -> int:
        return len(self.genes)

    @property
    def names(self) -> list[str]:
        return [g.name for g in self.genes]

    def random(self, rng: np.random.Generator, count: int) -> FloatArray:
        """Zufällige Population der Form (count, Genom-Länge)."""
        raw = rng.uniform(self.init_lows, self.init_highs, size=(count, self.length))
        return self.repair(raw)

    def repair(self, genomes: FloatArray) -> FloatArray:
        """Begrenzt alle Gene auf ihren Wertebereich und rundet ganzzahlige Gene."""
        out = np.clip(genomes, self.lows, self.highs)
        if self.integer_mask.any():
            out[..., self.integer_mask] = np.round(out[..., self.integer_mask])
        return out

    def normalize(self, genomes: FloatArray) -> FloatArray:
        """Skaliert Gene auf [0, 1] (für Abstände und Visualisierung)."""
        span = np.maximum(self.highs - self.lows, 1e-12)
        return (genomes - self.lows) / span

    def as_dict(self, genome: FloatArray) -> dict[str, float]:
        return {g.name: float(v) for g, v in zip(self.genes, genome, strict=True)}

    def fingerprint(self) -> str:
        """Hash des Schemas, damit Champions nur mit passendem Schema geladen werden."""
        payload = json.dumps(
            [(g.name, g.low, g.high, g.integer) for g in self.genes], separators=(",", ":")
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:12]
