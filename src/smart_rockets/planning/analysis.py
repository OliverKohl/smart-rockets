"""Statische Analyse eines Levels: Wegpunkte (A*), Distanzfelder und Lösbarkeit."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from smart_rockets.planning.astar import astar, distance_field, simplify_path
from smart_rockets.planning.occupancy import OccupancyGrid, build_grid
from smart_rockets.sim.level import Level

APPROACH_HEIGHT = 70.0
BLOCKED_DISTANCE = 1.0e6


@dataclass(frozen=True)
class LevelAnalysis:
    """Ergebnis der Planung für ein Level.

    targets:       Checkpoints in Reihenfolge, danach der Anflugpunkt über der Plattform.
    fields:        Pfaddistanz-Felder, Form (Ziele, Zeilen, Spalten); gesperrt = 1e6.
    leg_lengths:   Pfadlänge pro Teilstrecke (Start/Checkpoint -> nächstes Ziel).
    waypoints:     Wegpunkte (W, 2) der gesamten Route inklusive Ziele.
    waypoint_reach: Annahmeradius pro Wegpunkt, > 0 nur an Zielen, sonst 0 (Gen entscheidet).
    waypoint_is_target: True an Checkpoint- und Anflugpunkten.
    solvable:      True, wenn für alle Teilstrecken ein Pfad existiert.
    """

    grid: OccupancyGrid
    targets: tuple[tuple[float, float], ...]
    fields: NDArray[np.float32]
    leg_lengths: NDArray[np.float64]
    waypoints: NDArray[np.float64]
    waypoint_reach: NDArray[np.float64]
    waypoint_is_target: NDArray[np.bool_]
    solvable: bool

    @property
    def route_length(self) -> float:
        return float(self.leg_lengths.sum())


def approach_point(level: Level) -> tuple[float, float]:
    return (level.pad_x, level.pad_y - APPROACH_HEIGHT)


@lru_cache(maxsize=512)
def analyze_level(level: Level) -> LevelAnalysis:
    """Berechnet (und cached) die Planungsdaten eines Levels."""
    grid = build_grid(level)
    targets: list[tuple[float, float]] = [(x, y) for x, y, _ in level.checkpoints]
    radii: list[float] = [r for _, _, r in level.checkpoints]
    targets.append(approach_point(level))
    radii.append(30.0)

    fields = np.stack([distance_field(grid, t) for t in targets])
    fields = np.where(np.isfinite(fields), fields, BLOCKED_DISTANCE).astype(np.float32)

    waypoints: list[tuple[float, float]] = []
    reach: list[float] = []
    is_target: list[bool] = []
    leg_lengths: list[float] = []
    solvable = True
    previous = level.start
    for target, radius in zip(targets, radii, strict=True):
        path = astar(grid, previous, target)
        if path is None:
            solvable = False
            path = [previous, target]
        simple = simplify_path(grid, path)
        length = sum(
            float(np.hypot(b[0] - a[0], b[1] - a[1]))
            for a, b in zip(simple, simple[1:], strict=False)
        )
        leg_lengths.append(max(length, 1.0))
        for point in simple[1:-1]:
            waypoints.append(point)
            reach.append(0.0)
            is_target.append(False)
        waypoints.append(target)
        reach.append(radius * 0.6)
        is_target.append(True)
        previous = target

    return LevelAnalysis(
        grid=grid,
        targets=tuple(targets),
        fields=fields.astype(np.float32),
        leg_lengths=np.array(leg_lengths, dtype=np.float64),
        waypoints=np.array(waypoints, dtype=np.float64),
        waypoint_reach=np.array(reach, dtype=np.float64),
        waypoint_is_target=np.array(is_target, dtype=np.bool_),
        solvable=solvable,
    )
