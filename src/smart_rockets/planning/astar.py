"""A*-Suche, Dijkstra-Distanzfelder und Pfadvereinfachung auf dem Belegungsraster."""

from __future__ import annotations

import heapq
import math

import numpy as np
from numpy.typing import NDArray

from smart_rockets.planning.occupancy import OccupancyGrid

_NEIGHBORS = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, math.sqrt(2)),
    (1, -1, math.sqrt(2)),
    (-1, 1, math.sqrt(2)),
    (-1, -1, math.sqrt(2)),
)


def nearest_free_cell(grid: OccupancyGrid, col: int, row: int) -> tuple[int, int] | None:
    """Sucht ringförmig die nächste nicht gesperrte Zelle."""
    if not grid.blocked[row, col]:
        return col, row
    max_radius = max(grid.rows, grid.cols)
    for radius in range(1, max_radius):
        best: tuple[float, int, int] | None = None
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if max(abs(dr), abs(dc)) != radius:
                    continue
                r, c = row + dr, col + dc
                if 0 <= r < grid.rows and 0 <= c < grid.cols and not grid.blocked[r, c]:
                    dist = math.hypot(dr, dc)
                    if best is None or dist < best[0]:
                        best = (dist, c, r)
        if best is not None:
            return best[1], best[2]
    return None


def astar(
    grid: OccupancyGrid, start: tuple[float, float], goal: tuple[float, float]
) -> list[tuple[float, float]] | None:
    """A* mit oktilem Abstand als Heuristik. Liefert Weltkoordinaten oder ``None``."""
    s = nearest_free_cell(grid, *grid.to_cell(*start))
    g = nearest_free_cell(grid, *grid.to_cell(*goal))
    if s is None or g is None:
        return None

    def heuristic(c: int, r: int) -> float:
        dx, dy = abs(c - g[0]), abs(r - g[1])
        return (dx + dy) + (math.sqrt(2) - 2.0) * min(dx, dy)

    open_heap: list[tuple[float, float, int, int]] = [(heuristic(*s), 0.0, s[0], s[1])]
    best_cost: dict[tuple[int, int], float] = {s: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    while open_heap:
        _, cost_so_far, c, r = heapq.heappop(open_heap)
        if (c, r) == g:
            path = [(c, r)]
            while path[-1] in parent:
                path.append(parent[path[-1]])
            path.reverse()
            return [grid.to_world(pc, pr) for pc, pr in path]
        if cost_so_far > best_cost.get((c, r), math.inf):
            continue
        for dc, dr, step in _NEIGHBORS:
            nc, nr = c + dc, r + dr
            if not (0 <= nc < grid.cols and 0 <= nr < grid.rows) or grid.blocked[nr, nc]:
                continue
            if dc and dr and (grid.blocked[r, nc] or grid.blocked[nr, c]):
                continue
            new_cost = cost_so_far + step * float(grid.cost[nr, nc])
            if new_cost < best_cost.get((nc, nr), math.inf):
                best_cost[(nc, nr)] = new_cost
                parent[(nc, nr)] = (c, r)
                heapq.heappush(open_heap, (new_cost + heuristic(nc, nr), new_cost, nc, nr))
    return None


def distance_field(grid: OccupancyGrid, goal: tuple[float, float]) -> NDArray[np.float64]:
    """Dijkstra vom Ziel aus: geometrische Pfaddistanz in Pixeln (``inf`` = nicht erreichbar)."""
    field = np.full((grid.rows, grid.cols), np.inf, dtype=np.float64)
    g = nearest_free_cell(grid, *grid.to_cell(*goal))
    if g is None:
        return field
    field[g[1], g[0]] = 0.0
    heap: list[tuple[float, int, int]] = [(0.0, g[0], g[1])]
    while heap:
        dist, c, r = heapq.heappop(heap)
        if dist > field[r, c]:
            continue
        for dc, dr, step in _NEIGHBORS:
            nc, nr = c + dc, r + dr
            if not (0 <= nc < grid.cols and 0 <= nr < grid.rows) or grid.blocked[nr, nc]:
                continue
            if dc and dr and (grid.blocked[r, nc] or grid.blocked[nr, c]):
                continue
            nd = dist + step * grid.cell
            if nd < field[nr, nc]:
                field[nr, nc] = nd
                heapq.heappush(heap, (nd, nc, nr))
    return field


def line_of_sight(grid: OccupancyGrid, a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Prüft, ob die Strecke a-b ausschließlich durch freie Zellen verläuft."""
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    steps = max(int(length / (grid.cell * 0.5)), 1)
    for i in range(steps + 1):
        t = i / steps
        col, row = grid.to_cell(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        if grid.blocked[row, col]:
            return False
    return True


def simplify_path(
    grid: OccupancyGrid, path: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Reduziert einen Zellpfad auf wenige Eckpunkte (Sichtlinien-Vereinfachung)."""
    if len(path) <= 2:
        return list(path)
    result = [path[0]]
    anchor = 0
    while anchor < len(path) - 1:
        furthest = anchor + 1
        for j in range(len(path) - 1, anchor, -1):
            if line_of_sight(grid, path[anchor], path[j]):
                furthest = j
                break
        result.append(path[furthest])
        anchor = furthest
    return result
