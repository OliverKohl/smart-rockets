"""Der genetische Algorithmus (Inselmodell, SBX, Polynomial Mutation, Novelty, MAP-Elites).

Der Ablauf pro Generation folgt dem ask/tell-Muster:

1. ``genomes()``  - die zu bewertende Population (alle Inseln hintereinander),
2. Bewertung durch einen ``Evaluator`` (headless oder live im Viewer),
3. ``tell(result)`` - Selektion, Crossover, Mutation, Migration und Neustarts; danach liegt
   die nächste Generation in ``genomes()``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from smart_rockets.ga import operators
from smart_rockets.ga.evaluation import EvalResult, Evaluator
from smart_rockets.ga.map_elites import MapElitesArchive
from smart_rockets.ga.novelty import NoveltyArchive
from smart_rockets.ga.schema import GenomeSchema

FloatArray = NDArray[np.float64]

KIND_ELITE = 0
KIND_CHILD = 1
KIND_MIGRANT = 2
KIND_RESTART = 3


@dataclass(frozen=True)
class GAConfig:
    """Alle Hyperparameter des genetischen Algorithmus (aus ``configs/*.toml``, Abschnitt [ga])."""

    seed: int = 0
    islands: int = 4
    island_size: int = 50
    generations: int = 100
    elite_count: int = 2
    selection: str = "tournament"
    tournament_size: int = 3
    crossover: str = "sbx"
    crossover_prob: float = 0.9
    eta_c: float = 15.0
    block_size: int = 1
    mutation: str = "polynomial"
    eta_m: float = 20.0
    mutation_prob: float = 0.0  # 0 = automatic (mutation_rate_genes / genome length)
    mutation_rate_genes: float = 1.5
    self_adaptive: bool = True
    tau: float = 0.3
    migration_interval: int = 5
    migration_count: int = 2
    stagnation_generations: int = 15
    restart_fraction: float = 0.5
    novelty_weight: float = 0.0
    novelty_k: int = 10
    map_elites: bool = True
    map_elites_inject: int = 0
    memetic_top: int = 0
    memetic_steps: int = 0

    @staticmethod
    def from_dict(data: dict[str, Any]) -> GAConfig:
        known = {k: v for k, v in data.items() if k in GAConfig.__dataclass_fields__}
        return GAConfig(**known)


@dataclass
class GenerationStats:
    """Kennzahlen einer bewerteten Generation (werden vom Tracker protokolliert)."""

    generation: int
    best: float
    mean: float
    median: float
    worst: float
    diversity: float
    success_best: float
    success_mean: float
    novelty_mean: float
    archive_size: int
    map_elites_coverage: float
    island_best: list[float]
    restarts: int
    extras: dict[str, float] = field(default_factory=dict)

    def to_row(self) -> dict[str, float | int | str]:
        row: dict[str, float | int | str] = {
            "generation": self.generation,
            "best": self.best,
            "mean": self.mean,
            "median": self.median,
            "worst": self.worst,
            "diversity": self.diversity,
            "success_best": self.success_best,
            "success_mean": self.success_mean,
            "novelty_mean": self.novelty_mean,
            "archive_size": self.archive_size,
            "map_elites_coverage": self.map_elites_coverage,
            "restarts": self.restarts,
            "island_best": json.dumps([round(v, 3) for v in self.island_best]),
        }
        row.update(self.extras)
        return row


class GeneticAlgorithm:
    """Inselmodell-GA auf reellwertigen Genomen."""

    def __init__(self, schema: GenomeSchema, config: GAConfig) -> None:
        self.schema = schema
        self.config = config
        self.rng = np.random.Generator(np.random.PCG64(config.seed))
        length = schema.length
        self.population = schema.random(self.rng, config.islands * config.island_size).reshape(
            config.islands, config.island_size, length
        )
        self.scale = np.ones((config.islands, config.island_size))
        self.generation = 0
        self.history: list[GenerationStats] = []
        self.best_genomes: list[FloatArray] = []
        self.novelty = NoveltyArchive(k=config.novelty_k)
        self.map_elites = MapElitesArchive(length) if config.map_elites else None
        self.island_best_value = np.full(config.islands, -np.inf)
        self.island_stagnation = np.zeros(config.islands, dtype=np.int64)
        shape = (config.islands, config.island_size)
        self.kind = np.full(shape, KIND_CHILD, dtype=np.int8)
        self.parent_a = np.full(shape, -1, dtype=np.int64)
        self.parent_b = np.full(shape, -1, dtype=np.int64)
        self.pre_mutation = self.population.copy()
        self.last_fitness = np.full(shape, np.nan)
        self.last_descriptors = np.zeros((*shape, 4))
        self.last_novelty = np.zeros(shape)
        base = config.mutation_prob or min(config.mutation_rate_genes / length, 1.0)
        self.base_mutation_prob = base

    # --------------------------------------------------------------------- Zugriff

    @property
    def total_size(self) -> int:
        return self.config.islands * self.config.island_size

    def genomes(self) -> FloatArray:
        """Die aktuell zu bewertende Population als Matrix (Inseln * Größe, Gene)."""
        return self.population.reshape(self.total_size, self.schema.length)

    def best_genome(self) -> FloatArray:
        """Bestes Genom der zuletzt bewerteten Generation."""
        return self.best_genomes[-1] if self.best_genomes else self.genomes()[0]

    # ------------------------------------------------------------------------ tell

    def tell(self, result: EvalResult) -> GenerationStats:
        """Verarbeitet die Bewertung der aktuellen Population und erzeugt die nächste."""
        cfg = self.config
        isl, size, length = cfg.islands, cfg.island_size, self.schema.length
        flat_genomes = self.genomes().copy()
        fitness = result.fitness.reshape(isl, size)
        descriptors = result.descriptors.reshape(isl, size, -1)
        self.last_fitness = fitness.copy()
        self.last_descriptors = descriptors.copy()
        evaluated_population = self.population.copy()
        evaluated_scale = self.scale.copy()

        flat_desc = descriptors.reshape(isl * size, -1)
        novelty = self.novelty.novelty(flat_desc)
        self.novelty.update(flat_desc, novelty)
        self.last_novelty = novelty.reshape(isl, size)
        if self.map_elites is not None:
            self.map_elites.update(flat_genomes, result.fitness, result.descriptors)

        best_flat = int(np.argmax(result.fitness))
        self.best_genomes.append(flat_genomes[best_flat].copy())
        stats = self._stats(result, fitness, novelty)

        # Migration auf bewerteten Daten (Ring-Topologie)
        if cfg.migration_interval > 0 and (self.generation + 1) % cfg.migration_interval == 0:
            self._migrate(evaluated_population, evaluated_scale, fitness)

        new_population = np.empty_like(self.population)
        new_scale = np.empty_like(self.scale)
        restarts = 0
        for i in range(isl):
            self._track_stagnation(i, float(fitness[i].max()))
            pop, scl, kind, pa, pb, pre = self._breed_island(
                evaluated_population[i],
                evaluated_scale[i],
                fitness[i],
                novelty.reshape(isl, size)[i],
                i,
            )
            if self.island_stagnation[i] >= cfg.stagnation_generations:
                pop, scl, kind = self._restart_island(pop, scl, kind)
                self.island_stagnation[i] = 0
                restarts += 1
            new_population[i], new_scale[i] = pop, scl
            self.kind[i], self.parent_a[i], self.parent_b[i], self.pre_mutation[i] = (
                kind,
                pa,
                pb,
                pre,
            )
        stats.restarts = restarts
        self.population, self.scale = new_population, new_scale
        self.history.append(stats)
        self.generation += 1
        _ = length
        return stats

    # ------------------------------------------------------------------ Interna

    def _stats(
        self, result: EvalResult, fitness: FloatArray, novelty: FloatArray
    ) -> GenerationStats:
        norm = self.schema.normalize(self.genomes())
        diversity = float(np.mean(np.std(norm, axis=0)))
        best_idx = int(np.argmax(result.fitness))
        return GenerationStats(
            generation=self.generation,
            best=float(result.fitness.max()),
            mean=float(result.fitness.mean()),
            median=float(np.median(result.fitness)),
            worst=float(result.fitness.min()),
            diversity=diversity,
            success_best=float(result.success[best_idx]),
            success_mean=float(result.success.mean()),
            novelty_mean=float(novelty.mean()),
            archive_size=len(self.novelty.entries),
            map_elites_coverage=self.map_elites.coverage if self.map_elites else 0.0,
            island_best=[float(v) for v in fitness.max(axis=1)],
            restarts=0,
            extras=dict(result.extras),
        )

    def _track_stagnation(self, island: int, best: float) -> None:
        if best > self.island_best_value[island] + 1e-9:
            self.island_best_value[island] = best
            self.island_stagnation[island] = 0
        else:
            self.island_stagnation[island] += 1

    def _migrate(self, population: FloatArray, scale: FloatArray, fitness: FloatArray) -> None:
        cfg = self.config
        m = cfg.migration_count
        isl = cfg.islands
        if isl < 2 or m <= 0:
            return
        emigrants = []
        for i in range(isl):
            top = np.argsort(-fitness[i])[:m]
            emigrants.append(
                (population[i][top].copy(), scale[i][top].copy(), fitness[i][top].copy())
            )
        for i in range(isl):
            target = (i + 1) % isl
            worst = np.argsort(fitness[target])[:m]
            genomes, scl, fit = emigrants[i]
            population[target][worst] = genomes
            scale[target][worst] = scl
            fitness[target][worst] = fit

    def _selection_scores(self, fitness: FloatArray, novelty: FloatArray) -> FloatArray:
        w = self.config.novelty_weight
        if w <= 0.0:
            return fitness

        def norm(v: FloatArray) -> FloatArray:
            span = v.max() - v.min()
            return (v - v.min()) / span if span > 1e-12 else np.zeros_like(v)

        return (1.0 - w) * norm(fitness) + w * norm(novelty)

    def _breed_island(
        self,
        population: FloatArray,
        scale: FloatArray,
        fitness: FloatArray,
        novelty: FloatArray,
        island: int,
    ) -> tuple[
        FloatArray, FloatArray, NDArray[np.int8], NDArray[np.int64], NDArray[np.int64], FloatArray
    ]:
        cfg = self.config
        size = population.shape[0]
        elites = min(cfg.elite_count, size)
        order = np.argsort(-fitness)
        elite_idx = order[:elites]
        n_children = size - elites
        pairs = (n_children + 1) // 2
        score = self._selection_scores(fitness, novelty)
        ia = operators.select(cfg.selection, score, pairs, self.rng, cfg.tournament_size)
        ib = operators.select(cfg.selection, score, pairs, self.rng, cfg.tournament_size)
        same = ia == ib
        ib = np.where(same, (ib + 1) % size, ib)
        c1, c2 = operators.crossover(
            cfg.crossover,
            population[ia],
            population[ib],
            self.schema.lows,
            self.schema.highs,
            self.rng,
            cfg.eta_c,
            cfg.crossover_prob,
            cfg.block_size,
        )
        children = np.vstack([c1, c2])[:n_children]
        parent_a = np.concatenate([ia, ia])[:n_children]
        parent_b = np.concatenate([ib, ib])[:n_children]
        mean_scale = 0.5 * (scale[parent_a] + scale[parent_b])
        if cfg.self_adaptive:
            child_scale = np.clip(
                mean_scale * np.exp(cfg.tau * self.rng.normal(size=n_children)), 0.25, 4.0
            )
        else:
            child_scale = np.ones(n_children)
        pre_mutation = children.copy()
        gene_prob = np.clip(self.base_mutation_prob * child_scale, 0.0, 1.0)[:, None]
        children = operators.mutate(
            cfg.mutation,
            children,
            self.schema.lows,
            self.schema.highs,
            cfg.eta_m,
            gene_prob,
            self.rng,
        )
        children = self.schema.repair(children)

        new_pop = np.vstack([population[elite_idx], children])
        new_scale = np.concatenate([scale[elite_idx], child_scale])
        kind = np.concatenate(
            [np.full(elites, KIND_ELITE), np.full(n_children, KIND_CHILD)]
        ).astype(np.int8)
        pa = np.concatenate([elite_idx, parent_a]).astype(np.int64)
        pb = np.concatenate([elite_idx, parent_b]).astype(np.int64)
        pre = np.vstack([population[elite_idx], pre_mutation])

        if self.map_elites is not None and cfg.map_elites_inject > 0 and island == 0:
            inject = self.map_elites.sample(cfg.map_elites_inject, self.rng)
            for j, genome in enumerate(inject):
                slot = size - 1 - j
                if slot < elites:
                    break
                new_pop[slot] = genome
                kind[slot] = KIND_MIGRANT
        return new_pop, new_scale, kind, pa, pb, pre

    def _restart_island(
        self, population: FloatArray, scale: FloatArray, kind: NDArray[np.int8]
    ) -> tuple[FloatArray, FloatArray, NDArray[np.int8]]:
        """Ersetzt die hinteren Plätze (nach den Eliten) durch Zufallsgenome mit hoher Mutationsrate."""
        cfg = self.config
        size = population.shape[0]
        count = int(size * cfg.restart_fraction)
        start = max(cfg.elite_count, size - count)
        fresh = self.schema.random(self.rng, size - start)
        population = population.copy()
        population[start:] = fresh
        scale = scale.copy()
        scale[start:] = 2.0
        kind = kind.copy()
        kind[start:] = KIND_RESTART
        return population, scale, kind

    # ----------------------------------------------------------------------- Lauf

    def run(
        self,
        evaluator: Evaluator,
        on_generation: Callable[[GenerationStats, GeneticAlgorithm], None] | None = None,
        generations: int | None = None,
    ) -> list[GenerationStats]:
        """Führt den GA headless aus (optional mit memetischer Nachbesserung)."""
        total = self.config.generations if generations is None else generations
        for _ in range(total):
            gen = self.generation
            result = evaluator.evaluate(self.genomes(), gen)
            if self.config.memetic_top > 0 and self.config.memetic_steps > 0:
                result = self._memetic(evaluator, result, gen)
            evaluator.on_generation_end(gen, result)
            stats = self.tell(result)
            if on_generation is not None:
                on_generation(stats, self)
        return self.history

    def _memetic(self, evaluator: Evaluator, result: EvalResult, generation: int) -> EvalResult:
        """Hill-Climbing auf den besten Individuen jeder Insel (lokale Feinsuche)."""
        cfg = self.config
        flat = self.genomes()
        span = self.schema.highs - self.schema.lows
        top = np.argsort(-result.fitness)[: cfg.memetic_top * cfg.islands]
        for _ in range(cfg.memetic_steps):
            trial = flat[top] + self.rng.normal(0.0, 0.02, size=(len(top), flat.shape[1])) * span
            trial = self.schema.repair(trial)
            probe = flat.copy()
            probe[top] = trial
            trial_result = evaluator.evaluate(probe, generation)
            better = trial_result.fitness[top] > result.fitness[top]
            for k, idx in enumerate(top):
                if better[k]:
                    flat[idx] = trial[k]
                    result.fitness[idx] = trial_result.fitness[idx]
                    result.descriptors[idx] = trial_result.descriptors[idx]
                    result.success[idx] = trial_result.success[idx]
        self.population = flat.reshape(self.population.shape)
        return result

    # ------------------------------------------------------------------ Checkpoint

    def save_checkpoint(self, path: Path) -> None:
        """Speichert den vollständigen Zustand, damit ein Lauf fortgesetzt werden kann."""
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path / "state.npz",
            population=self.population,
            scale=self.scale,
            island_best_value=self.island_best_value,
            island_stagnation=self.island_stagnation,
            best_genomes=np.array(self.best_genomes),
            novelty_archive=np.array(self.novelty.entries).reshape(-1, 4),
            me_fitness=self.map_elites.fitness if self.map_elites else np.zeros(0),
            me_genomes=self.map_elites.genomes if self.map_elites else np.zeros(0),
        )
        meta = {
            "generation": self.generation,
            "rng_state": self.rng.bit_generator.state,
            "config": asdict(self.config),
            "schema": self.schema.fingerprint(),
            "history": [asdict(h) for h in self.history],
        }
        (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def load_checkpoint(self, path: Path) -> None:
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        if meta["schema"] != self.schema.fingerprint():
            raise ValueError("checkpoint schema does not match the current genome schema")
        data = np.load(path / "state.npz")
        self.population = data["population"]
        self.scale = data["scale"]
        self.island_best_value = data["island_best_value"]
        self.island_stagnation = data["island_stagnation"]
        self.best_genomes = list(data["best_genomes"])
        self.novelty.entries = list(data["novelty_archive"])
        if self.map_elites is not None and data["me_fitness"].size:
            self.map_elites.fitness = data["me_fitness"]
            self.map_elites.genomes = data["me_genomes"]
        self.generation = int(meta["generation"])
        self.rng.bit_generator.state = meta["rng_state"]
        self.history = [GenerationStats(**h) for h in meta["history"]]
        self.pre_mutation = self.population.copy()
