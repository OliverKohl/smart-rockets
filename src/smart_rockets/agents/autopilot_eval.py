"""Bewertung von Autopilot-Genomen über viele Levels (Curriculum, robuste Fitness)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from smart_rockets.agents.autopilot import AutopilotController, AutopilotParams, autopilot_schema
from smart_rockets.ga.evaluation import EvalResult
from smart_rockets.ga.fitness import capsule_fraction, swarm_fitness, time_fraction
from smart_rockets.planning.analysis import LevelAnalysis, analyze_level
from smart_rockets.sim.generator import LEVEL_SETS, difficulty_for_seed, generate_level
from smart_rockets.sim.level import Level
from smart_rockets.sim.swarm import Swarm

FloatArray = NDArray[np.float64]


@lru_cache(maxsize=4096)
def cached_level(seed: int) -> Level:
    return generate_level(seed)


@dataclass(frozen=True)
class AutopilotEvalConfig:
    """Einstellungen der Autopilot-Bewertung."""

    levels_per_generation: int = 8
    resample_every: int = 5
    robust_lambda: float = 0.25
    train_pool: int = 300
    curriculum: bool = True
    start_difficulty: int = 1
    promote_threshold: float = 0.6
    promote_min_generations: int = 8
    workers: int = 0
    seed: int = 0


class LevelRun:
    """Ein Swarm samt Autopilot-Steuerung in einem Level."""

    def __init__(self, level: Level, genomes: FloatArray) -> None:
        self.level = level
        self.analysis: LevelAnalysis = analyze_level(level)
        self.swarm = Swarm(level, genomes.shape[0], self.analysis)
        params = AutopilotParams.from_genomes(autopilot_schema(), genomes)
        self.controller = AutopilotController(self.swarm, self.analysis, params)

    @property
    def finished(self) -> bool:
        return self.swarm.all_done

    def advance(self, ticks: int) -> None:
        for _ in range(ticks):
            if self.swarm.all_done:
                return
            self.swarm.step(self.controller.act())

    def measures(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """(Fitness, gelandet, Deskriptoren (n, 4)) dieses Levels."""
        sw = self.swarm
        fitness, landed = swarm_fitness(sw)
        elapsed = np.maximum(sw.elapsed_seconds(), 1e-6)
        desc = np.stack(
            [
                time_fraction(sw),
                capsule_fraction(sw),
                self.controller.avoid_fraction(),
                np.clip(sw.thrust_used / elapsed, 0.0, 1.0),
            ],
            axis=1,
        )
        return fitness, landed, desc


def _run_level_task(level: Level, genomes: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    run = LevelRun(level, genomes)
    while not run.finished:
        run.advance(600)
    return run.measures()


def aggregate(
    per_level: list[tuple[FloatArray, FloatArray, FloatArray]], robust_lambda: float
) -> EvalResult:
    """Fasst die Ergebnisse über mehrere Levels zusammen: Mittelwert - lambda * Streuung."""
    fits = np.stack([m[0] for m in per_level], axis=1)
    landed = np.stack([m[1] for m in per_level], axis=1)
    desc = np.mean(np.stack([m[2] for m in per_level], axis=0), axis=0)
    fitness = fits.mean(axis=1) - robust_lambda * fits.std(axis=1)
    return EvalResult(fitness=fitness, descriptors=desc, success=landed.mean(axis=1))


class AutopilotSession:
    """Schrittweise Bewertung: alle ausgewählten Levels laufen im Gleichschritt."""

    def __init__(
        self, runs: list[LevelRun], robust_lambda: float, extras: dict[str, float]
    ) -> None:
        self.runs = runs
        self.robust_lambda = robust_lambda
        self.extras = extras

    @property
    def levels(self) -> list[Level]:
        return [r.level for r in self.runs]

    @property
    def swarms(self) -> list[Swarm]:
        return [r.swarm for r in self.runs]

    @property
    def finished(self) -> bool:
        return all(r.finished for r in self.runs)

    def advance(self, ticks: int) -> None:
        for r in self.runs:
            r.advance(ticks)

    def result(self) -> EvalResult:
        result = aggregate([r.measures() for r in self.runs], self.robust_lambda)
        result.extras.update(self.extras)
        return result


class AutopilotEvaluator:
    """Bewertet Autopilot-Genome auf einer Stichprobe der Trainings-Levels."""

    def __init__(self, config: AutopilotEvalConfig | None = None) -> None:
        self.config = config or AutopilotEvalConfig()
        self.difficulty = self.config.start_difficulty if self.config.curriculum else 5
        self._generations_at_difficulty = 0
        seeds = list(LEVEL_SETS["train"].seeds)[: self.config.train_pool]
        self.pool: dict[int, list[int]] = {d: [] for d in range(1, 6)}
        for s in seeds:
            self.pool[difficulty_for_seed(s)].append(s)
        self._executor: ProcessPoolExecutor | None = None

    def sample_levels(self, generation: int) -> list[Level]:
        """Zieht deterministisch die Level dieser Generation (abhängig von Seed und Generation)."""
        block = generation // max(self.config.resample_every, 1) + 1000 * self.difficulty
        rng = np.random.Generator(np.random.PCG64([self.config.seed, block, 11]))
        allowed = [s for d in range(1, self.difficulty + 1) for s in self.pool[d]]
        k = min(self.config.levels_per_generation, len(allowed))
        chosen = rng.choice(len(allowed), size=k, replace=False)
        return [cached_level(allowed[i]) for i in chosen]

    def _extras(self, levels: list[Level]) -> dict[str, float]:
        return {"difficulty": float(self.difficulty), "levels": float(len(levels))}

    def begin(self, genomes: FloatArray, generation: int) -> AutopilotSession:
        levels = self.sample_levels(generation)
        runs = [LevelRun(level, genomes) for level in levels]
        return AutopilotSession(runs, self.config.robust_lambda, self._extras(levels))

    def evaluate(self, genomes: FloatArray, generation: int) -> EvalResult:
        levels = self.sample_levels(generation)
        if self.config.workers > 1:
            if self._executor is None:
                self._executor = ProcessPoolExecutor(max_workers=self.config.workers)
            futures = [self._executor.submit(_run_level_task, lv, genomes) for lv in levels]
            measures = [f.result() for f in futures]
        else:
            measures = [_run_level_task(lv, genomes) for lv in levels]
        result = aggregate(measures, self.config.robust_lambda)
        result.extras.update(self._extras(levels))
        return result

    def on_generation_end(self, generation: int, result: EvalResult) -> None:
        """Curriculum: Schwierigkeit erhöhen, wenn die besten Individuen oft landen."""
        if not self.config.curriculum or self.difficulty >= 5:
            return
        self._generations_at_difficulty += 1
        top = np.argsort(-result.fitness)[: max(len(result.fitness) // 10, 1)]
        ready = self._generations_at_difficulty >= self.config.promote_min_generations
        if ready and float(result.success[top].mean()) >= self.config.promote_threshold:
            self.difficulty += 1
            self._generations_at_difficulty = 0

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None
