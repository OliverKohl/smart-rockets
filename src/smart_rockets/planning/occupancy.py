"""Belegungsraster eines Levels als Grundlage für die Pfadplanung."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from smart_rockets.sim.level import Level

CELL_SIZE = 16.0
STATIC_MARGIN = 40.0
SOFT_COST_MOVER = 5.0
SOFT_COST_LASER = 4.0


@dataclass(frozen=True)
class OccupancyGrid:
    """Gitter aus quadratischen Zellen.

    ``blocked`` markiert feste Wände (inklusive Sicherheitsabstand), ``cost`` ist ein
    Kostenfaktor (>= 1) für Zellen, die von beweglichen Hindernissen oder Lasern überstrichen
    werden. Diese sind nicht gesperrt, werden aber vom Planer gemieden.
    """

    cell: float
    blocked: NDArray[np.bool_]
    cost: NDArray[np.float64]

    @property
    def rows(self) -> int:
        return int(self.blocked.shape[0])

    @property
    def cols(self) -> int:
        return int(self.blocked.shape[1])

    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Gibt (Spalte, Zeile) der Zelle zurück, die den Weltpunkt enthält."""
        col = min(max(int(x // self.cell), 0), self.cols - 1)
        row = min(max(int(y // self.cell), 0), self.rows - 1)
        return col, row

    def to_world(self, col: int, row: int) -> tuple[float, float]:
        return ((col + 0.5) * self.cell, (row + 0.5) * self.cell)


def _rect_mask(
    xs: NDArray[np.floating[Any]],
    ys: NDArray[np.floating[Any]],
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
) -> NDArray[np.bool_]:
    return (np.abs(xs[None, :] - cx) <= half_w) & (np.abs(ys[:, None] - cy) <= half_h)


def build_grid(
    level: Level, margin: float = STATIC_MARGIN, cell: float = CELL_SIZE
) -> OccupancyGrid:
    """Erzeugt das Belegungsraster eines Levels."""
    cols = int(np.ceil(level.width / cell))
    rows = int(np.ceil(level.height / cell))
    xs = (np.arange(cols) + 0.5) * cell
    ys = (np.arange(rows) + 0.5) * cell
    blocked = np.zeros((rows, cols), dtype=np.bool_)
    cost = np.ones((rows, cols), dtype=np.float64)

    blocked[:, xs < margin] = True
    blocked[:, xs > level.width - margin] = True
    blocked[ys < margin, :] = True
    blocked[ys > level.height - margin, :] = True

    for o in level.obstacles:
        if o.kind == "wall":
            blocked |= _rect_mask(xs, ys, o.x, o.y, o.w / 2 + margin, o.h / 2 + margin)
        elif o.kind == "mover":
            mask = _rect_mask(
                xs, ys, o.x, o.y, o.w / 2 + abs(o.amp_x) + margin, o.h / 2 + abs(o.amp_y) + margin
            )
            cost[mask] = np.maximum(cost[mask], SOFT_COST_MOVER)
        else:
            mask = _rect_mask(xs, ys, o.x, o.y, o.w / 2 + margin, o.h / 2 + margin)
            cost[mask] = np.maximum(cost[mask], SOFT_COST_LASER)

    pad_cx, pad_cy = level.pad_center
    blocked |= _rect_mask(xs, ys, pad_cx, pad_cy, level.pad_w / 2 + 4.0, 12.0 / 2 + 4.0)
    return OccupancyGrid(cell=cell, blocked=blocked, cost=cost)
