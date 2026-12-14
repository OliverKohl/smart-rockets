"""Genetic operators, schema, engine."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from smart_rockets.ga.engine import GAConfig, GeneticAlgorithm
from smart_rockets.ga.evaluation import EvalResult
from smart_rockets.ga.map_elites import MapElitesArchive
from smart_rockets.ga.novelty import NoveltyArchive
from smart_rockets.ga.operators import (
    polynomial_mutation,
    sbx_crossover,
    tournament_select,
)
from smart_rockets.ga.schema import GeneSpec, GenomeSchema
from smart_rockets.mlops.stats import wilson_interval


def make_schema(length: int = 6) -> GenomeSchema:
    genes = [GeneSpec(f"g{i}", -5.0, 5.0) for i in range(length - 1)]
    genes.append(GeneSpec("count", 1.0, 9.0, integer=True))
    return GenomeSchema("test", tuple(genes))


@given(st.integers(0, 10_000), st.floats(2.0, 30.0))
@settings(max_examples=40, deadline=None)
def test_sbx_and_mutation_respect_bounds(seed: int, eta: float) -> None:
    rng = np.random.Generator(np.random.PCG64(seed))
    lows, highs = np.full(8, -3.0), np.full(8, 7.0)
    a = rng.uniform(lows, highs, size=(20, 8))
    b = rng.uniform(lows, highs, size=(20, 8))
    c1, c2 = sbx_crossover(a, b, lows, highs, eta, rng)
    for child in (c1, c2):
        assert (child >= lows - 1e-9).all() and (child <= highs + 1e-9).all()
    m = polynomial_mutation(c1, lows, highs, eta, np.full((20, 1), 0.5), rng)
    assert (m >= lows - 1e-9).all() and (m <= highs + 1e-9).all()


def test_identical_parents_give_identical_children() -> None:
    rng = np.random.Generator(np.random.PCG64(0))
    lows, highs = np.zeros(5), np.ones(5)
    a = rng.random((10, 5))
    c1, c2 = sbx_crossover(a, a.copy(), lows, highs, 15.0, rng)
    assert np.allclose(c1, a) and np.allclose(c2, a)


def test_tournament_prefers_fitter_individuals() -> None:
    rng = np.random.Generator(np.random.PCG64(1))
    fitness = np.arange(100, dtype=float)
    chosen = tournament_select(fitness, 2000, 4, rng)
    assert fitness[chosen].mean() > 60


def test_schema_repair_and_integer_genes() -> None:
    schema = make_schema()
    rng = np.random.Generator(np.random.PCG64(2))
    genomes = schema.random(rng, 50)
    assert genomes.shape == (50, 6)
    assert np.allclose(genomes[:, -1], np.round(genomes[:, -1]))
    wild = np.full((1, 6), 100.0)
    repaired = schema.repair(wild)
    assert repaired[0, 0] == 5.0 and repaired[0, -1] == 9.0
    assert schema.fingerprint() == make_schema().fingerprint()


def sphere_result(genomes: np.ndarray) -> EvalResult:
    fitness = -np.sum(genomes[:, :-1] ** 2, axis=1)
    n = genomes.shape[0]
    desc = np.clip(np.abs(genomes[:, :4]) / 5.0, 0, 1)
    return EvalResult(fitness=fitness, descriptors=desc, success=np.zeros(n))


def run_sphere(seed: int, generations: int = 40) -> tuple[GeneticAlgorithm, list[float]]:
    cfg = GAConfig(seed=seed, islands=2, island_size=30, generations=generations)
    ga = GeneticAlgorithm(make_schema(), cfg)
    best = []
    for _ in range(generations):
        stats = ga.tell(sphere_result(ga.genomes()))
        best.append(stats.best)
    return ga, best


def test_ga_optimises_sphere_function() -> None:
    _, best = run_sphere(3)
    assert best[-1] > best[0]
    assert best[-1] > -1.0


def test_ga_is_deterministic_for_equal_seed() -> None:
    a, _ = run_sphere(5, 15)
    b, _ = run_sphere(5, 15)
    c, _ = run_sphere(6, 15)
    assert np.array_equal(a.genomes(), b.genomes())
    assert not np.array_equal(a.genomes(), c.genomes())


def test_checkpoint_roundtrip(tmp_path) -> None:
    ga, _ = run_sphere(7, 8)
    ga.save_checkpoint(tmp_path / "ck")
    other = GeneticAlgorithm(make_schema(), ga.config)
    other.load_checkpoint(tmp_path / "ck")
    assert other.generation == ga.generation
    assert np.array_equal(other.genomes(), ga.genomes())
    s1 = ga.tell(sphere_result(ga.genomes()))
    s2 = other.tell(sphere_result(other.genomes()))
    assert s1.best == s2.best
    assert np.array_equal(ga.genomes(), other.genomes())


def test_novelty_and_map_elites() -> None:
    rng = np.random.Generator(np.random.PCG64(0))
    desc = rng.random((30, 4))
    archive = NoveltyArchive(k=5, max_size=20, add_per_generation=3)
    nov = archive.novelty(desc)
    assert nov.shape == (30,)
    archive.update(desc, nov)
    assert archive.novelty(desc).shape == (30,)
    me = MapElitesArchive(genome_length=3, bins=4)
    genomes = rng.random((30, 3))
    fitness = rng.random(30)
    assert me.update(genomes, fitness, desc) > 0
    assert 0 < me.filled <= 16
    assert me.sample(5, rng).shape == (5, 3)


def test_wilson_interval_contains_estimate() -> None:
    p, lo, hi = wilson_interval(30, 100)
    assert lo < p < hi
    assert lo >= 0.0 and hi <= 1.0
