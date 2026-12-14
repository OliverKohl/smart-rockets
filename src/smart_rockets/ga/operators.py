"""Genetische Operatoren für reellwertig kodierte Genome (vollständig vektorisiert).

Alle Funktionen arbeiten auf Matrizen (Individuen x Gene) und erhalten einen
``numpy.random.Generator``; es gibt keinen globalen Zufall. Quellen der Standardverfahren:
SBX und Polynomial Mutation nach Deb & Agrawal (1995) bzw. Deb (NSGA-II).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# ---------------------------------------------------------------------- Selektion


def tournament_select(
    fitness: FloatArray, count: int, tournament_size: int, rng: np.random.Generator
) -> IntArray:
    """Turnierselektion: je Platz gewinnt das beste von ``tournament_size`` Zufallskandidaten."""
    n = fitness.shape[0]
    contenders = rng.integers(0, n, size=(count, tournament_size))
    best = np.argmax(fitness[contenders], axis=1)
    return np.asarray(contenders[np.arange(count), best], dtype=np.int64)


def rank_select(
    fitness: FloatArray, count: int, rng: np.random.Generator, pressure: float = 1.7
) -> IntArray:
    """Lineare Rangselektion (Baker). ``pressure`` in [1, 2]."""
    n = fitness.shape[0]
    order = np.argsort(fitness)  # aufsteigend: Rang 0 = schlechtestes
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n)
    probs = (2.0 - pressure + 2.0 * (pressure - 1.0) * ranks / max(n - 1, 1)) / n
    probs = probs / probs.sum()
    return np.asarray(rng.choice(n, size=count, p=probs), dtype=np.int64)


def roulette_select(fitness: FloatArray, count: int, rng: np.random.Generator) -> IntArray:
    """Fitness-proportionale Selektion (nur zu Demonstrationszwecken; anfällig für Ausreißer)."""
    shifted = fitness - fitness.min() + 1e-9
    probs = shifted / shifted.sum()
    return np.asarray(rng.choice(fitness.shape[0], size=count, p=probs), dtype=np.int64)


def select(
    method: str,
    fitness: FloatArray,
    count: int,
    rng: np.random.Generator,
    tournament_size: int = 3,
) -> IntArray:
    if method == "tournament":
        return tournament_select(fitness, count, tournament_size, rng)
    if method == "rank":
        return rank_select(fitness, count, rng)
    if method == "roulette":
        return roulette_select(fitness, count, rng)
    raise ValueError(f"unknown selection method: {method}")


# ---------------------------------------------------------------------- Crossover


def sbx_crossover(
    parents_a: FloatArray,
    parents_b: FloatArray,
    lows: FloatArray,
    highs: FloatArray,
    eta: float,
    rng: np.random.Generator,
    crossover_prob: float = 0.9,
) -> tuple[FloatArray, FloatArray]:
    """Simulated Binary Crossover (begrenzte Variante). Liefert zwei Kinder je Elternpaar."""
    n, length = parents_a.shape
    x1 = np.minimum(parents_a, parents_b)
    x2 = np.maximum(parents_a, parents_b)
    diff = x2 - x1
    active = (
        (rng.random((n, 1)) < crossover_prob) & (rng.random((n, length)) < 0.5) & (diff > 1e-14)
    )
    safe = np.where(diff > 1e-14, diff, 1.0)
    u = rng.random((n, length))
    expo = 1.0 / (eta + 1.0)

    def spread(beta: FloatArray) -> FloatArray:
        alpha = 2.0 - np.power(beta, -(eta + 1.0))
        return np.where(
            u <= 1.0 / alpha,
            np.power(u * alpha, expo),
            np.power(1.0 / np.maximum(2.0 - u * alpha, 1e-12), expo),
        )

    beta_low = 1.0 + 2.0 * (x1 - lows) / safe
    beta_high = 1.0 + 2.0 * (highs - x2) / safe
    c1 = 0.5 * ((x1 + x2) - spread(beta_low) * diff)
    c2 = 0.5 * ((x1 + x2) + spread(beta_high) * diff)
    c1 = np.clip(c1, lows, highs)
    c2 = np.clip(c2, lows, highs)
    swap = rng.random((n, length)) < 0.5
    child1 = np.where(active, np.where(swap, c2, c1), parents_a)
    child2 = np.where(active, np.where(swap, c1, c2), parents_b)
    return child1, child2


def blx_crossover(
    parents_a: FloatArray,
    parents_b: FloatArray,
    lows: FloatArray,
    highs: FloatArray,
    rng: np.random.Generator,
    alpha: float = 0.3,
) -> tuple[FloatArray, FloatArray]:
    """BLX-alpha: Kind gleichverteilt im um alpha erweiterten Elternintervall."""
    lo = np.minimum(parents_a, parents_b)
    hi = np.maximum(parents_a, parents_b)
    d = hi - lo
    low = lo - alpha * d
    high = hi + alpha * d
    c1 = np.clip(rng.uniform(low, high), lows, highs)
    c2 = np.clip(rng.uniform(low, high), lows, highs)
    return c1, c2


def uniform_crossover(
    parents_a: FloatArray, parents_b: FloatArray, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """Jedes Gen stammt mit 50 % Wahrscheinlichkeit von Elternteil A bzw. B."""
    mask = rng.random(parents_a.shape) < 0.5
    return np.where(mask, parents_a, parents_b), np.where(mask, parents_b, parents_a)


def point_crossover(
    parents_a: FloatArray,
    parents_b: FloatArray,
    rng: np.random.Generator,
    points: int = 1,
    block: int = 1,
) -> tuple[FloatArray, FloatArray]:
    """Ein- oder Mehrpunkt-Crossover. ``block`` erzwingt Schnitte an Blockgrenzen
    (z. B. 3 Gene = ein Flugsegment), damit Segmente intakt bleiben."""
    n, length = parents_a.shape
    blocks = max(length // block, 2)
    cuts = np.sort(rng.integers(1, blocks, size=(n, points)), axis=1) * block
    positions = np.arange(length)[None, :]
    swap = np.zeros((n, length), dtype=bool)
    for i in range(points):
        swap ^= positions >= cuts[:, i : i + 1]
    return np.where(swap, parents_b, parents_a), np.where(swap, parents_a, parents_b)


def crossover(
    method: str,
    parents_a: FloatArray,
    parents_b: FloatArray,
    lows: FloatArray,
    highs: FloatArray,
    rng: np.random.Generator,
    eta: float = 15.0,
    crossover_prob: float = 0.9,
    block: int = 1,
) -> tuple[FloatArray, FloatArray]:
    if method == "sbx":
        return sbx_crossover(parents_a, parents_b, lows, highs, eta, rng, crossover_prob)
    if method == "blx":
        return blx_crossover(parents_a, parents_b, lows, highs, rng)
    if method == "uniform":
        return uniform_crossover(parents_a, parents_b, rng)
    if method == "one_point":
        return point_crossover(parents_a, parents_b, rng, 1, block)
    if method == "two_point":
        return point_crossover(parents_a, parents_b, rng, 2, block)
    raise ValueError(f"unknown crossover method: {method}")


# ----------------------------------------------------------------------- Mutation


def polynomial_mutation(
    genomes: FloatArray,
    lows: FloatArray,
    highs: FloatArray,
    eta: float,
    gene_prob: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """Polynomial Mutation (Deb). ``gene_prob`` hat die Form (n, 1) oder (n, L)."""
    span = np.maximum(highs - lows, 1e-12)
    delta1 = (genomes - lows) / span
    delta2 = (highs - genomes) / span
    u = rng.random(genomes.shape)
    power = 1.0 / (eta + 1.0)
    low_side = 2.0 * u + (1.0 - 2.0 * u) * np.power(1.0 - delta1, eta + 1.0)
    high_side = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * np.power(1.0 - delta2, eta + 1.0)
    deltaq = np.where(
        u <= 0.5,
        np.power(np.maximum(low_side, 0.0), power) - 1.0,
        1.0 - np.power(np.maximum(high_side, 0.0), power),
    )
    mutate = rng.random(genomes.shape) < gene_prob
    return np.asarray(np.clip(np.where(mutate, genomes + deltaq * span, genomes), lows, highs))


def gaussian_mutation(
    genomes: FloatArray,
    lows: FloatArray,
    highs: FloatArray,
    sigma_fraction: float,
    gene_prob: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """Gauß-Mutation mit Standardabweichung als Anteil des Wertebereichs."""
    span = highs - lows
    noise = rng.normal(0.0, sigma_fraction, size=genomes.shape) * span
    mutate = rng.random(genomes.shape) < gene_prob
    return np.asarray(np.clip(np.where(mutate, genomes + noise, genomes), lows, highs))


def mutate(
    method: str,
    genomes: FloatArray,
    lows: FloatArray,
    highs: FloatArray,
    eta: float,
    gene_prob: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    if method == "polynomial":
        return polynomial_mutation(genomes, lows, highs, eta, gene_prob, rng)
    if method == "gaussian":
        return gaussian_mutation(genomes, lows, highs, 0.1, gene_prob, rng)
    raise ValueError(f"unknown mutation method: {method}")
