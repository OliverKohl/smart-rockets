"""Fitness-Funktion: gestuft (abgestürzt < unterwegs < gelandet) und pfadbasiert."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from smart_rockets.sim.constants import CRASHED, LANDED
from smart_rockets.sim.swarm import Swarm

FloatArray = NDArray[np.float64]

PROGRESS_WEIGHT = 850.0
CAPSULE_WEIGHT_UNLANDED = 10.0
CRASH_PENALTY = 30.0
TOUCHDOWN_WEIGHT = 80.0
APPROACH_RADIUS = 40.0
TOUCHDOWN_DISTANCE = 150.0


def swarm_fitness(swarm: Swarm) -> tuple[FloatArray, FloatArray]:
    """Berechnet (Fitness, gelandet 0/1) je Rakete.

    * Gelandet: die Spielwertung (>= 1000), identisch zur Wertung des Menschen.
    * Nicht gelandet: 850 * Routenfortschritt (Pfaddistanz, nicht Luftlinie, damit Sackgassen
      nicht belohnt werden), ein kleiner Kapselbonus und - sobald der Anflugpunkt erreicht
      wurde - ein Aufsetz-Bonus (Nähe zur Plattform und sanfte Endgeschwindigkeit), minus eine
      Absturzstrafe. Dieser Wert bleibt immer unter 1000, eine Landung ist also stets besser.
    """
    landed = swarm.status == LANDED
    crashed = swarm.status == CRASHED
    unlanded = (
        PROGRESS_WEIGHT * swarm.progress()
        + CAPSULE_WEIGHT_UNLANDED * swarm.capsule_count
        + TOUCHDOWN_WEIGHT * _touchdown_score(swarm)
        - CRASH_PENALTY * crashed
    )
    fitness = np.where(landed, swarm.game_score(), unlanded)
    return np.asarray(fitness, dtype=np.float64), landed.astype(np.float64)


def time_fraction(swarm: Swarm) -> FloatArray:
    return np.asarray(swarm.elapsed_seconds() / swarm.level.max_time, dtype=np.float64)


def capsule_fraction(swarm: Swarm) -> FloatArray:
    total = len(swarm.level.capsules)
    if total == 0:
        return np.zeros(swarm.n)
    return np.asarray(swarm.capsule_count / total, dtype=np.float64)


def _touchdown_score(swarm: Swarm) -> FloatArray:
    """0..1: Wie nah und wie sanft endete der Flug an der Plattform (nur nach dem Anflug)."""
    if swarm.analysis is None:
        return np.zeros(swarm.n)
    last = len(swarm.analysis.targets) - 1
    reached = (swarm.next_target >= last) & (swarm.best_leg_distance < APPROACH_RADIUS)
    p = swarm.physics
    lvl = swarm.level
    pad_cx, pad_cy = lvl.pad_center
    distance = np.hypot(swarm.x - pad_cx, swarm.y - pad_cy)
    closeness = 1.0 - np.clip(distance / TOUCHDOWN_DISTANCE, 0.0, 1.0)
    excess = np.maximum.reduce(
        [
            np.abs(swarm.vy) / p.max_landing_vy,
            np.abs(swarm.vx) / p.max_landing_vx,
            np.abs(swarm.angle) / p.max_landing_angle,
        ]
    )
    softness = 1.0 - np.clip((excess - 1.0) / 4.0, 0.0, 1.0)
    return np.asarray(reached * closeness * (0.3 + 0.7 * softness), dtype=np.float64)
