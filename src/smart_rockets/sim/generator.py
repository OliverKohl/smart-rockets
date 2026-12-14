"""Prozeduraler Level-Generator mit Lösbarkeits-Validierung.

Ein Seed bestimmt das Level eindeutig. Die Schwierigkeit (1..5) leitet sich aus dem Seed ab,
damit Level-Sets (train/validation/test) über Seed-Bereiche definiert werden können.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from smart_rockets.planning.analysis import analyze_level
from smart_rockets.sim.constants import PHYSICS
from smart_rockets.sim.level import Level, Obstacle, WindZone

WIDTH = 1600.0
HEIGHT = 900.0
LEDGE_WIDTH = 220.0
START_HOVER = 70.0


@dataclass(frozen=True)
class LevelSet:
    """Benannter Seed-Bereich. ``train`` wird trainiert, ``test`` nie gesehen."""

    name: str
    first_seed: int
    count: int

    @property
    def seeds(self) -> range:
        return range(self.first_seed, self.first_seed + self.count)


LEVEL_SETS: dict[str, LevelSet] = {
    "train": LevelSet("train", 0, 1000),
    "validation": LevelSet("validation", 1000, 200),
    "test": LevelSet("test", 2000, 200),
}


def difficulty_for_seed(seed: int) -> int:
    """Schwierigkeit 1..5, gleichmäßig über die Seeds verteilt."""
    return 1 + seed % 5


def _ledge(x: float, top: float, width: float) -> Obstacle:
    return Obstacle("wall", x, (top + HEIGHT) / 2, width, HEIGHT - top)


def _inside_wall(level_obstacles: list[Obstacle], x: float, y: float, margin: float) -> bool:
    for o in level_obstacles:
        reach_x = o.w / 2 + abs(o.amp_x) + margin
        reach_y = o.h / 2 + abs(o.amp_y) + margin
        if abs(x - o.x) <= reach_x and abs(y - o.y) <= reach_y:
            return True
    return False


def _build(seed: int, difficulty: int, attempt: int) -> Level:
    rng = np.random.default_rng([seed, attempt, 7])
    start_top = float(rng.uniform(640, 800))
    pad_top = float(rng.uniform(640, 800))
    start_x = float(rng.uniform(120, 200))
    pad_x = float(rng.uniform(1380, 1480))
    obstacles: list[Obstacle] = [
        _ledge(start_x, start_top, LEDGE_WIDTH),
        _ledge(pad_x, pad_top + PHYSICS.pad_height, LEDGE_WIDTH),
    ]

    pillar_count = 2 + difficulty // 2 + (1 if difficulty == 5 else 0)
    xs = np.linspace(420.0, 1180.0, pillar_count) + rng.uniform(-30, 30, pillar_count)
    for i, px in enumerate(xs):
        width = float(rng.uniform(60, 100))
        max_height = 380.0 + 40.0 * difficulty
        height = float(rng.uniform(220.0, max_height))
        if i % 2 == 0:
            obstacles.append(Obstacle("wall", float(px), HEIGHT - height / 2, width, height))
        else:
            obstacles.append(Obstacle("wall", float(px), height / 2, width, height))

    movers = max(difficulty - 2, 0)
    for _ in range(movers):
        mx = float(rng.uniform(500, 1100))
        my = float(rng.uniform(250, 600))
        horizontal = bool(rng.integers(0, 2))
        obstacles.append(
            Obstacle(
                "mover",
                mx,
                my,
                float(rng.uniform(70, 110)),
                float(rng.uniform(40, 70)),
                amp_x=float(rng.uniform(40, 110)) if horizontal else 0.0,
                amp_y=0.0 if horizontal else float(rng.uniform(40, 110)),
                period=float(rng.uniform(4.0, 7.0)),
                phase=float(rng.uniform(0, 1)),
            )
        )
    lasers = max(difficulty - 3, 0)
    for _ in range(lasers):
        lx = float(rng.uniform(600, 1200))
        obstacles.append(
            Obstacle(
                "laser",
                lx,
                float(rng.uniform(300, 500)),
                14.0,
                float(rng.uniform(200, 320)),
                period=float(rng.uniform(2.5, 4.5)),
                phase=float(rng.uniform(0, 1)),
                duty=float(rng.uniform(0.4, 0.6)),
            )
        )

    wind: tuple[WindZone, ...] = ()
    if difficulty >= 3:
        direction = 1.0 if rng.integers(0, 2) else -1.0
        wind = (
            WindZone(
                x=float(rng.uniform(600, 1000)),
                y=450.0,
                w=float(rng.uniform(250, 400)),
                h=700.0,
                fx=direction * float(rng.uniform(25, 55)),
                fy=0.0,
            ),
        )

    capsules: list[tuple[float, float]] = []
    tries = 0
    while len(capsules) < min(1 + difficulty // 2, 3) and tries < 100:
        tries += 1
        cx = float(rng.uniform(350, 1250))
        cy = float(rng.uniform(150, 700))
        if not _inside_wall(obstacles, cx, cy, 60.0):
            capsules.append((cx, cy))

    checkpoints: list[tuple[float, float, float]] = []
    tries = 0
    while len(checkpoints) < min(max(difficulty - 2, 0), 2) and tries < 100:
        tries += 1
        kx = float(rng.uniform(500, 1200))
        ky = float(rng.uniform(200, 650))
        if not _inside_wall(obstacles, kx, ky, 70.0):
            checkpoints.append((kx, ky, 46.0))
    checkpoints.sort(key=lambda c: c[0])

    return Level(
        name=f"gen-{seed}",
        start=(start_x, start_top - START_HOVER),
        pad_x=pad_x,
        pad_y=pad_top,
        pad_w=140.0,
        obstacles=tuple(obstacles),
        capsules=tuple(capsules),
        checkpoints=tuple(checkpoints),
        wind=wind,
    )


def validate_level(level: Level) -> bool:
    """Ein Level ist gültig, wenn die gesamte Route (A*) existiert und plausibel lang ist."""
    analysis = analyze_level(level)
    if not analysis.solvable:
        return False
    straight = math.hypot(level.pad_x - level.start[0], level.pad_y - level.start[1])
    return analysis.route_length < 4.0 * straight + 800.0


@lru_cache(maxsize=4096)
def generate_level(seed: int, difficulty: int | None = None) -> Level:
    """Erzeugt deterministisch ein gültiges Level für den Seed."""
    diff = difficulty_for_seed(seed) if difficulty is None else difficulty
    for attempt in range(50):
        candidate = _build(seed, diff, attempt)
        if validate_level(candidate):
            analysis = analyze_level(candidate)
            par = analysis.route_length / 130.0 + 5.0
            return Level(
                name=candidate.name,
                start=candidate.start,
                pad_x=candidate.pad_x,
                pad_y=candidate.pad_y,
                pad_w=candidate.pad_w,
                obstacles=candidate.obstacles,
                capsules=candidate.capsules,
                checkpoints=candidate.checkpoints,
                wind=candidate.wind,
                par_time=round(par, 1),
                max_time=round(par * 2.2 + 10.0, 1),
            )
    raise RuntimeError(f"no valid level found for seed {seed}")


def generate_level_set(name: str, limit: int | None = None) -> list[Level]:
    """Erzeugt die Level eines benannten Sets (optional nur die ersten ``limit``)."""
    seeds = LEVEL_SETS[name].seeds
    chosen = list(seeds)[:limit] if limit is not None else list(seeds)
    return [generate_level(s) for s in chosen]
