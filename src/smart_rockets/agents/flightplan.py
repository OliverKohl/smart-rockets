"""Typ A: Das Flugplan-Genom (Lehrbuch-Modus, steuert blind ohne Sensoren).

Ein Gen-Triple ist ein Flugsegment ``(Schub, Drehen, Dauer)``. Das Genom besteht aus
``segments`` solcher Segmente und beschreibt einen festen Ablauf. Es gilt nur für das Level,
auf dem es trainiert wurde, macht aber die Evolution besonders anschaulich.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from smart_rockets.ga.evaluation import EvalResult
from smart_rockets.ga.fitness import capsule_fraction, swarm_fitness, time_fraction
from smart_rockets.ga.schema import GeneSpec, GenomeSchema
from smart_rockets.planning.analysis import analyze_level
from smart_rockets.sim.level import Level
from smart_rockets.sim.swarm import Swarm

FloatArray = NDArray[np.float64]
GENES_PER_SEGMENT = 3


def flightplan_schema(segments: int = 100) -> GenomeSchema:
    """Schema mit ``segments`` Segmenten (je Schub, Drehen, Dauer in Ticks)."""
    genes: list[GeneSpec] = []
    for i in range(segments):
        genes.append(GeneSpec(f"seg{i}_thrust", 0.0, 1.0, init_low=0.2, init_high=0.8))
        genes.append(GeneSpec(f"seg{i}_turn", -1.0, 1.0))
        genes.append(GeneSpec(f"seg{i}_ticks", 6.0, 40.0, integer=True))
    return GenomeSchema("flightplan", tuple(genes))


def expand_actions(genomes: FloatArray, total_ticks: int) -> NDArray[np.float64]:
    """Entfaltet Genome zu Aktionstabellen der Form (n, total_ticks, 2)."""
    n = genomes.shape[0]
    segs = genomes.reshape(n, -1, GENES_PER_SEGMENT)
    thrust = np.concatenate([segs[:, :, 0], np.zeros((n, 1))], axis=1)
    turn = np.concatenate([segs[:, :, 1], np.zeros((n, 1))], axis=1)
    durations = np.maximum(np.round(segs[:, :, 2]), 1.0)
    cumulative = np.cumsum(durations, axis=1)
    ticks = np.arange(total_ticks)
    table = np.zeros((n, total_ticks, 2))
    last = thrust.shape[1] - 1
    for i in range(n):
        idx = np.minimum(np.searchsorted(cumulative[i], ticks, side="right"), last)
        table[i, :, 0] = thrust[i, idx]
        table[i, :, 1] = turn[i, idx]
    return table


@dataclass(frozen=True)
class FlightPlanEvalConfig:
    """Einstellungen der Flugplan-Bewertung."""

    horizon_growth: bool = True
    horizon_start_fraction: float = 0.25
    horizon_growth_generations: int = 60


class FlightPlanSession:
    """Schrittweise Bewertung einer Population auf einem Level."""

    def __init__(self, level: Level, genomes: FloatArray, horizon_ticks: int) -> None:
        self.level = level
        self.analysis = analyze_level(level)
        self.swarm = Swarm(level, genomes.shape[0], self.analysis)
        self.table = expand_actions(genomes, level.max_ticks)
        self.horizon_ticks = horizon_ticks

    @property
    def swarms(self) -> list[Swarm]:
        return [self.swarm]

    @property
    def finished(self) -> bool:
        return self.swarm.all_done or self.swarm.tick >= self.horizon_ticks

    def advance(self, ticks: int) -> None:
        for _ in range(ticks):
            if self.finished:
                return
            self.swarm.step(self.table[:, self.swarm.tick, :])

    def result(self) -> EvalResult:
        sw = self.swarm
        fitness, landed = swarm_fitness(sw)
        desc = np.stack(
            [
                time_fraction(sw),
                capsule_fraction(sw),
                np.clip(sw.x / sw.level.width, 0.0, 1.0),
                np.clip(sw.y / sw.level.height, 0.0, 1.0),
            ],
            axis=1,
        )
        return EvalResult(
            fitness=fitness,
            descriptors=desc,
            success=landed,
            extras={"horizon_ticks": float(self.horizon_ticks)},
        )


class FlightPlanEvaluator:
    """Bewertet Flugplan-Genome auf einem festen Level (mit wachsendem Horizont)."""

    def __init__(self, level: Level, config: FlightPlanEvalConfig | None = None) -> None:
        self.level = level
        self.config = config or FlightPlanEvalConfig()

    def horizon_for(self, generation: int) -> int:
        cfg = self.config
        total = self.level.max_ticks
        if not cfg.horizon_growth:
            return total
        frac = cfg.horizon_start_fraction + (1.0 - cfg.horizon_start_fraction) * min(
            generation / max(cfg.horizon_growth_generations, 1), 1.0
        )
        return int(total * frac)

    def begin(self, genomes: FloatArray, generation: int) -> FlightPlanSession:
        return FlightPlanSession(self.level, genomes, self.horizon_for(generation))

    def evaluate(self, genomes: FloatArray, generation: int) -> EvalResult:
        session = self.begin(genomes, generation)
        session.advance(session.horizon_ticks)
        return session.result()

    def on_generation_end(self, generation: int, result: EvalResult) -> None:
        return None
