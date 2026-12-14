"""Raum-Zeit-Planung: ein Weg, der beweglichen Hindernissen und Lasern zeitlich ausweicht.

Bewegliche Blöcke und Laser folgen festen Zeitplänen. Der Planer sucht deshalb mit A* im
dreidimensionalen Raum (Spalte, Zeile, Zeitschritt) und darf an jeder Stelle *warten*. Das
Ergebnis ist ein Referenzflug: wo die Rakete zu welchem Zeitpunkt sein soll. Der Autopilot
folgt ihm mit einem Regler. Es gibt keinerlei Lernen zur Laufzeit; der Plan hängt nur vom
Level ab und wird pro Level einmal berechnet.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from smart_rockets.planning.analysis import analyze_level
from smart_rockets.planning.astar import distance_field, nearest_free_cell
from smart_rockets.planning.occupancy import CELL_SIZE, OccupancyGrid, _rect_mask
from smart_rockets.sim.level import Level

FloatArray = NDArray[np.float64]

PLAN_DT = 0.25
DYNAMIC_MARGIN = 30.0
MAX_EXPANSIONS = 150_000
MARGINS = (30.0, 22.0, 14.0)
RAMP_STEPS = 8  # first steps after take-off: at most 1 cell per step
GOAL_SLOW_DISTANCE = 96.0  # slow moves close to a target (checkpoint or approach point)
MAX_STEPS = 360
CAPSULE_MAX_DETOUR = 110.0
FUEL_LIMIT_S = 17.5
SMOOTH_WINDOWS = (5,)
SMOOTH_TARGET_SLACK = 5.0

MAX_MOVE = 2  # cells per time step (2 cells * 16 px / 0.25 s = 128 px/s along an axis)
_MOVES = tuple(
    (dc, dr, math.hypot(dc, dr))
    for dc in range(-MAX_MOVE, MAX_MOVE + 1)
    for dr in range(-MAX_MOVE, MAX_MOVE + 1)
)


@dataclass(frozen=True, eq=False)
class TimedPlan:
    """Referenzflug: Position je Zeitschritt ``k * dt`` (danach wird die letzte gehalten)."""

    dt: float
    points: FloatArray

    @property
    def duration(self) -> float:
        return float((len(self.points) - 1) * self.dt)

    def velocity_many(self, times: FloatArray) -> FloatArray:
        return _velocity_many(self, times)

    def sample(self, t: float) -> tuple[FloatArray, FloatArray]:
        """Sollposition und Sollgeschwindigkeit zur Zeit ``t`` (linear interpoliert)."""
        last = len(self.points) - 1
        f = min(max(t / self.dt, 0.0), float(last))
        i = int(f)
        j = min(i + 1, last)
        frac = f - i
        pos = self.points[i] * (1.0 - frac) + self.points[j] * frac
        vel = (self.points[j] - self.points[i]) / self.dt if f < last else np.zeros(2)
        return pos, vel


def _velocity_many(plan: TimedPlan, times: FloatArray) -> FloatArray:
    """Sollgeschwindigkeit für viele Zeitpunkte gleichzeitig, Form (n, 2)."""
    last = len(plan.points) - 1
    f = np.clip(times / plan.dt, 0.0, float(last))
    i = np.minimum(f.astype(np.int64), last)
    j = np.minimum(i + 1, last)
    vel = (plan.points[j] - plan.points[i]) / plan.dt
    return np.where((f < last)[:, None], vel, 0.0)


def _blocked_windows(
    level: Level, grid: OccupancyGrid, steps: int, margin: float
) -> NDArray[np.bool_]:
    """Sperrmasken je Zeitschritt: statische Wände plus alles, was dort gerade überstreicht."""
    xs = (np.arange(grid.cols) + 0.5) * grid.cell
    ys = (np.arange(grid.rows) + 0.5) * grid.cell
    oset = level.obstacle_set
    dynamic = [i for i, o in enumerate(level.obstacles) if o.kind != "wall"]
    masks = np.repeat(grid.blocked[None, :, :], steps, axis=0)
    for k in range(steps):
        for frac in (0.0, 0.5, 1.0):
            t = (k + frac) * PLAN_DT
            cx, cy, active = oset.state_at(t)
            for i in dynamic:
                if not active[i]:
                    continue
                masks[k] |= _rect_mask(
                    xs,
                    ys,
                    float(cx[i]),
                    float(cy[i]),
                    float(oset.half_w[i]) + margin,
                    float(oset.half_h[i]) + margin,
                )
    return masks


def _search(
    masks: NDArray[np.bool_],
    start: tuple[int, int],
    k0: int,
    goal: tuple[int, int],
    field: NDArray[np.float32],
    start_flight: bool = False,
) -> list[tuple[int, int]] | None:
    """A* in (Zeile, Spalte, Zeit). Gibt die Zellen ab Schritt ``k0`` zurück (Index = Schritt)."""
    steps, rows, cols = masks.shape
    step_px = CELL_SIZE * MAX_MOVE * math.sqrt(2.0)

    def key(k: int, r: int, c: int) -> int:
        return int((k * rows + r) * cols + c)

    start_key = key(k0, start[1], start[0])
    heap: list[tuple[float, int, int, int, int]] = [
        (float(field[start[1], start[0]]) / step_px, k0, k0, start[1], start[0])
    ]
    parent: dict[int, int] = {start_key: -1}
    closed: set[int] = set()
    expansions = 0
    while heap:
        _, _, k, r, c = heapq.heappop(heap)
        here = key(k, r, c)
        if here in closed:
            continue
        closed.add(here)
        if (c, r) == goal:
            cells: list[tuple[int, int]] = []
            cur = here
            while cur != -1:
                cell = cur % (rows * cols)
                cells.append((cell % cols, cell // cols))
                cur = parent[cur]
            cells.reverse()
            return cells
        expansions += 1
        if expansions > MAX_EXPANSIONS or k + 1 >= steps:
            continue
        window = masks[k]
        if window[r, c]:
            continue
        slow = (k - k0 < RAMP_STEPS and start_flight) or float(field[r, c]) < GOAL_SLOW_DISTANCE
        for dc, dr, move in _MOVES:
            if slow and (abs(dc) > 1 or abs(dr) > 1):
                continue
            nc, nr = c + dc, r + dr
            if not (0 <= nc < cols and 0 <= nr < rows) or window[nr, nc]:
                continue
            if (dc or dr) and (abs(dc) > 1 or abs(dr) > 1):
                mc, mr = c + round(dc / 2), r + round(dr / 2)
                if window[mr, mc] or window[r, nc] or window[nr, c]:
                    continue
            elif dc and dr and (window[r, nc] or window[nr, c]):
                continue
            nxt = key(k + 1, nr, nc)
            if nxt in closed or nxt in parent:
                continue
            parent[nxt] = here
            g = (k + 1 - k0) + 0.01 * move
            h = float(field[nr, nc]) / step_px
            heapq.heappush(heap, (g + h, k + 1, k + 1, nr, nc))
    return None


def _segment_targets(
    level: Level, grid: OccupancyGrid, fields: NDArray[np.float32], with_capsules: bool
) -> list[tuple[NDArray[np.float32], tuple[float, float]]]:
    """Reihenfolge der Ziele (inklusive sinnvoller Kapsel-Umwege) mit ihren Distanzfeldern."""
    an = analyze_level(level)
    targets = list(an.targets)
    ordered: list[tuple[NDArray[np.float32], tuple[float, float]]] = []
    previous = level.start
    capsules = list(level.capsules) if with_capsules else []
    cap_fields = {c: distance_field(grid, c).astype(np.float32) for c in capsules}
    for index, target in enumerate(targets):
        field_t = fields[index]
        sc = grid.to_cell(*previous)
        direct = float(field_t[sc[1], sc[0]])
        chosen: list[tuple[float, tuple[float, float]]] = []
        for cap in list(capsules):
            cc = grid.to_cell(*cap)
            if grid.blocked[cc[1], cc[0]]:
                continue
            to_cap = float(cap_fields[cap][sc[1], sc[0]])
            from_cap = float(field_t[cc[1], cc[0]])
            if to_cap + from_cap - direct <= CAPSULE_MAX_DETOUR and to_cap < 1.0e5:
                chosen.append((to_cap, cap))
                capsules.remove(cap)
        for _, cap in sorted(chosen):
            ordered.append((cap_fields[cap], cap))
        ordered.append((field_t, target))
        previous = target
    return ordered


def _smooth(raw: FloatArray, window: int) -> FloatArray:
    if window <= 1 or len(raw) <= window:
        return raw
    half = window // 2
    padded = np.concatenate([np.repeat(raw[:1], half, 0), raw, np.repeat(raw[-1:], half, 0)])
    kernel = np.ones(window) / window
    smooth = np.stack([np.convolve(padded[:, d], kernel, mode="valid") for d in range(2)], axis=1)
    smooth[0], smooth[-1] = raw[0], raw[-1]
    return smooth


def _smooth_validated(
    raw: FloatArray,
    masks: NDArray[np.bool_],
    grid: OccupancyGrid,
    targets: list[tuple[float, float]],
) -> FloatArray:
    """Strongest smoothing that stays collision-free (in space-time) and still hits all targets.

    A smooth reference excites the attitude loop far less than the zig-zag of a grid path.
    """
    steps = masks.shape[0]
    base = [min(float(np.hypot(*(raw - np.array(t)).T).min()), 1e9) for t in targets]
    for window in SMOOTH_WINDOWS:
        cand = _smooth(raw, window)
        ok = True
        for k, (x, y) in enumerate(cand):
            col, row = grid.to_cell(float(x), float(y))
            if masks[min(k, steps - 1), row, col]:
                ok = False
                break
        if ok:
            for t, b in zip(targets, base, strict=True):
                if float(np.hypot(*(cand - np.array(t)).T).min()) > b + SMOOTH_TARGET_SLACK:
                    ok = False
                    break
        if ok:
            return cand
    return _smooth(raw, SMOOTH_WINDOWS[-1])


def _plan(level: Level, with_capsules: bool, margin: float) -> TimedPlan | None:
    an = analyze_level(level)
    grid = an.grid
    steps = min(int(level.max_time / PLAN_DT) + 1, MAX_STEPS)
    masks = _blocked_windows(level, grid, steps, margin)
    sequence = _segment_targets(level, grid, an.fields, with_capsules)
    here = nearest_free_cell(grid, *grid.to_cell(*level.start))
    if here is None:
        return None
    cells: list[tuple[int, int]] = [here]
    k = 0
    for field, target in sequence:
        goal = nearest_free_cell(grid, *grid.to_cell(*target))
        if goal is None:
            return None
        path = _search(masks, cells[-1], k, goal, field, start_flight=(k == 0))
        if path is None:
            return None
        cells.extend(path[1:])
        k += len(path) - 1
    raw = np.array([grid.to_world(c, r) for c, r in cells], dtype=np.float64)
    pts = _smooth_validated(raw, masks, grid, [t for _, t in sequence])
    return TimedPlan(dt=PLAN_DT, points=pts)


@lru_cache(maxsize=1024)
def plan_timed(level: Level) -> TimedPlan | None:
    """Raum-Zeit-Plan eines Levels oder ``None`` (keine dynamischen Hindernisse / kein Weg)."""
    if not any(o.kind != "wall" for o in level.obstacles):
        return None
    if not analyze_level(level).solvable:
        return None
    candidates: list[tuple[float, float, TimedPlan]] = []
    for margin in MARGINS:
        for with_capsules in (True, False):
            plan = _plan(level, with_capsules, margin)
            if plan is not None:
                candidates.append((plan.duration, margin, plan))
    if not candidates:
        return None
    # Fuel is the scarce resource (hovering costs ~5.3 units/s): keep the safest plan unless it
    # is too long to fly on the available fuel, then fall back to the fastest one.
    preferred = candidates[0][2]
    if preferred.duration <= FUEL_LIMIT_S:
        return preferred
    fastest = min(candidates, key=lambda c: c[0])
    return fastest[2]
    return None
