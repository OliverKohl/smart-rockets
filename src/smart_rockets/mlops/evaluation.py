"""Bewertung von Genomen auf festen Level-Mengen (Validierung und Test)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from smart_rockets.agents.autopilot_eval import LevelRun, cached_level
from smart_rockets.agents.flightplan import FlightPlanSession
from smart_rockets.sim.constants import LANDED
from smart_rockets.sim.generator import LEVEL_SETS
from smart_rockets.sim.level import Level

FloatArray = NDArray[np.float64]


@dataclass
class LevelEvaluation:
    """Ergebnisse von K Genomen auf V Levels (jeweils Form (K, V))."""

    landed: NDArray[np.bool_]
    score: FloatArray
    time: FloatArray

    @property
    def landing_rate(self) -> FloatArray:
        return np.asarray(self.landed.mean(axis=1), dtype=np.float64)

    @property
    def mean_score(self) -> FloatArray:
        return np.asarray(self.score.mean(axis=1), dtype=np.float64)


def set_levels(name: str, count: int) -> list[Level]:
    """Die ersten ``count`` Level eines benannten Sets (train/validation/test)."""
    seeds = list(LEVEL_SETS[name].seeds)[:count]
    return [cached_level(s) for s in seeds]


def evaluate_autopilots(genomes: FloatArray, levels: list[Level]) -> LevelEvaluation:
    """Lässt ``K`` Autopiloten jedes Level fliegen."""
    landed, score, elapsed = [], [], []
    for level in levels:
        run = LevelRun(level, genomes)
        while not run.finished:
            run.advance(600)
        sw = run.swarm
        landed.append(sw.status == LANDED)
        score.append(sw.game_score())
        elapsed.append(sw.elapsed_seconds())
    return LevelEvaluation(
        landed=np.stack(landed, axis=1),
        score=np.stack(score, axis=1),
        time=np.stack(elapsed, axis=1),
    )


def evaluate_flightplans(genomes: FloatArray, level: Level) -> LevelEvaluation:
    """Spielt ``K`` Flugpläne auf ihrem Level ab (ein Level, daher Form (K, 1))."""
    session = FlightPlanSession(level, genomes, level.max_ticks)
    session.advance(level.max_ticks)
    sw = session.swarm
    return LevelEvaluation(
        landed=(sw.status == LANDED)[:, None],
        score=sw.game_score()[:, None],
        time=sw.elapsed_seconds()[:, None],
    )
