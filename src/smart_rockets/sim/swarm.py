"""Vektorisierte Simulation vieler Raketen in einem Level.

Alle Raketen eines ``Swarm`` teilen sich Level und Zeit, besitzen aber eigene Zustände.
Für den Menschen wird ein Swarm mit ``n=1`` verwendet, für das Training mit ``n=Population``.
Die Simulation ist vollständig deterministisch und kennt keinen Zufall.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from smart_rockets.planning.analysis import LevelAnalysis
from smart_rockets.sim.constants import CRASHED, FLYING, LANDED, PHYSICS, PhysicsParams
from smart_rockets.sim.level import Level

FloatArray = NDArray[np.float64]


class Swarm:
    """Zustand und Zeitschritt von ``n`` Raketen."""

    def __init__(
        self,
        level: Level,
        n: int,
        analysis: LevelAnalysis | None = None,
        physics: PhysicsParams = PHYSICS,
    ) -> None:
        self.level = level
        self.n = n
        self.physics = physics
        self.analysis = analysis
        self.tick = 0
        f = np.float64
        self.x = np.full(n, level.start[0], dtype=f)
        self.y = np.full(n, level.start[1], dtype=f)
        self.vx = np.zeros(n, dtype=f)
        self.vy = np.zeros(n, dtype=f)
        self.angle = np.zeros(n, dtype=f)
        self.omega = np.zeros(n, dtype=f)
        self.fuel = np.full(n, level.fuel, dtype=f)
        self.status = np.full(n, FLYING, dtype=np.int8)
        self.finish_tick = np.full(n, -1, dtype=np.int64)
        self.landing_quality = np.zeros(n, dtype=f)
        self.next_target = np.zeros(n, dtype=np.int64)
        self.collected = np.zeros((n, len(level.capsules)), dtype=np.bool_)
        self.thrust_used = np.zeros(n, dtype=f)
        self.best_leg_distance = np.full(n, 1.0e6, dtype=f)
        self._capsule_xy = np.array(level.capsules, dtype=f).reshape(-1, 2)
        self._checkpoints = np.array(level.checkpoints, dtype=f).reshape(-1, 3)
        self._update_leg_distance()

    # ------------------------------------------------------------------ Zustand

    @property
    def time(self) -> float:
        return self.tick * self.physics.dt

    @property
    def alive(self) -> NDArray[np.bool_]:
        alive: NDArray[np.bool_] = self.status == FLYING
        return alive

    @property
    def all_done(self) -> bool:
        return bool(np.all(self.status != FLYING)) or self.tick >= self.level.max_ticks

    @property
    def capsule_count(self) -> NDArray[np.int64]:
        return self.collected.sum(axis=1).astype(np.int64)

    @property
    def num_checkpoints(self) -> int:
        return len(self.level.checkpoints)

    @property
    def checkpoints_passed(self) -> NDArray[np.int64]:
        return np.minimum(self.next_target, self.num_checkpoints)

    # ---------------------------------------------------------------- Fortschritt

    def _field_distance(self) -> FloatArray:
        """Pfaddistanz jeder Rakete zu ihrem aktuellen Ziel (nur mit Analyse)."""
        assert self.analysis is not None
        grid = self.analysis.grid
        col = np.clip((self.x // grid.cell).astype(np.int64), 0, grid.cols - 1)
        row = np.clip((self.y // grid.cell).astype(np.int64), 0, grid.rows - 1)
        target = np.minimum(self.next_target, len(self.analysis.targets) - 1)
        return self.analysis.fields[target, row, col].astype(np.float64)

    def _update_leg_distance(self) -> None:
        if self.analysis is None:
            return
        self.best_leg_distance = np.minimum(self.best_leg_distance, self._field_distance())

    def progress(self) -> FloatArray:
        """Fortschritt entlang der Route in [0, 1] (benötigt eine Level-Analyse)."""
        assert self.analysis is not None
        legs = len(self.analysis.targets)
        leg = np.minimum(self.next_target, legs - 1)
        length = self.analysis.leg_lengths[leg]
        frac = np.clip(1.0 - self.best_leg_distance / length, 0.0, 1.0)
        value = (leg + frac) / legs
        return np.where(self.status == LANDED, 1.0, value)

    # ----------------------------------------------------------------- Zeitschritt

    def step(self, actions: FloatArray) -> None:
        """Simuliert einen Tick. ``actions`` hat die Form (n, 2): Schub in [0,1], Drehen in [-1,1]."""
        p = self.physics
        alive = self.alive
        if not alive.any():
            self.tick += 1
            return
        thrust = np.clip(actions[:, 0], 0.0, 1.0) * alive * (self.fuel > 0.0)
        turn = np.clip(actions[:, 1], -1.0, 1.0) * alive

        omega = (self.omega + turn * p.turn_accel * p.dt) * (1.0 - p.angular_damping * p.dt)
        omega = np.clip(omega, -p.max_omega, p.max_omega)
        angle = self.angle + omega * p.dt

        wind_x, wind_y = self._wind()
        ax = p.thrust_accel * thrust * np.sin(angle) + wind_x - p.linear_drag * self.vx
        ay = -p.thrust_accel * thrust * np.cos(angle) + p.gravity + wind_y - p.linear_drag * self.vy
        vx = self.vx + ax * p.dt
        vy = self.vy + ay * p.dt

        self.omega = np.where(alive, omega, self.omega)
        self.angle = np.where(alive, angle, self.angle)
        self.vx = np.where(alive, vx, self.vx)
        self.vy = np.where(alive, vy, self.vy)
        self.x = np.where(alive, self.x + self.vx * p.dt, self.x)
        self.y = np.where(alive, self.y + self.vy * p.dt, self.y)
        self.fuel = np.maximum(self.fuel - p.fuel_rate * thrust * p.dt, 0.0)
        self.thrust_used += thrust * p.dt
        self.tick += 1

        self._collect_capsules(alive)
        self._pass_checkpoints(alive)
        self._collide(alive)
        self._update_leg_distance()

    def _wind(self) -> tuple[FloatArray, FloatArray]:
        wx = np.zeros(self.n)
        wy = np.zeros(self.n)
        for z in self.level.wind:
            inside = (np.abs(self.x - z.x) <= z.w / 2) & (np.abs(self.y - z.y) <= z.h / 2)
            wx += inside * z.fx
            wy += inside * z.fy
        return wx, wy

    def _collect_capsules(self, alive: NDArray[np.bool_]) -> None:
        if self._capsule_xy.shape[0] == 0:
            return
        reach = self.physics.rocket_radius + self.physics.capsule_radius
        dx = self.x[:, None] - self._capsule_xy[None, :, 0]
        dy = self.y[:, None] - self._capsule_xy[None, :, 1]
        hit = (dx * dx + dy * dy < reach * reach) & alive[:, None] & ~self.collected
        gained = hit.sum(axis=1)
        self.collected |= hit
        self.fuel = np.minimum(self.fuel + gained * self.physics.capsule_fuel, self.level.fuel)

    def _pass_checkpoints(self, alive: NDArray[np.bool_]) -> None:
        k = self.num_checkpoints
        if k == 0:
            return
        idx = np.minimum(self.next_target, k - 1)
        cp = self._checkpoints[idx]
        dist = np.hypot(self.x - cp[:, 0], self.y - cp[:, 1])
        passed = alive & (self.next_target < k) & (dist < cp[:, 2])
        if passed.any():
            self.next_target = self.next_target + passed.astype(np.int64)
            self.best_leg_distance = np.where(passed, 1.0e6, self.best_leg_distance)

    def _collide(self, alive: NDArray[np.bool_]) -> None:
        p = self.physics
        lvl = self.level
        r = p.rocket_radius
        crashed = (self.x < r) | (self.x > lvl.width - r) | (self.y < r) | (self.y > lvl.height - r)
        oset = lvl.obstacle_set
        if oset.count:
            cx, cy, active = oset.state_at(self.time)
            dx = np.maximum(np.abs(self.x[:, None] - cx[None, :]) - oset.half_w[None, :], 0.0)
            dy = np.maximum(np.abs(self.y[:, None] - cy[None, :]) - oset.half_h[None, :], 0.0)
            hit = (dx * dx + dy * dy < r * r) & active[None, :]
            crashed |= hit.any(axis=1)

        pad_cx, pad_cy = lvl.pad_center
        pdx = np.maximum(np.abs(self.x - pad_cx) - lvl.pad_w / 2, 0.0)
        pdy = np.maximum(np.abs(self.y - pad_cy) - p.pad_height / 2, 0.0)
        on_pad = pdx * pdx + pdy * pdy < r * r
        speed_ok = (
            (np.abs(self.vy) <= p.max_landing_vy)
            & (np.abs(self.vx) <= p.max_landing_vx)
            & (np.abs(self.angle) <= p.max_landing_angle)
            & (np.abs(self.x - pad_cx) <= lvl.pad_w / 2)
            & (self.y < pad_cy)
        )
        landed = alive & on_pad & speed_ok & ~crashed
        crashed = alive & (crashed | (on_pad & ~speed_ok))
        quality = 1.0 - np.clip(
            np.maximum.reduce(
                [
                    np.abs(self.vy) / p.max_landing_vy,
                    np.abs(self.vx) / p.max_landing_vx,
                    np.abs(self.angle) / p.max_landing_angle,
                ]
            ),
            0.0,
            1.0,
        )
        self.status = np.where(landed, LANDED, np.where(crashed, CRASHED, self.status)).astype(
            np.int8
        )
        newly = landed | crashed
        self.finish_tick = np.where(newly, self.tick, self.finish_tick)
        self.landing_quality = np.where(landed, quality, self.landing_quality)

    # --------------------------------------------------------------------- Wertung

    def elapsed_seconds(self) -> FloatArray:
        """Verstrichene Zeit je Rakete (bis zur Landung/Absturz bzw. bis jetzt)."""
        ticks = np.where(self.finish_tick >= 0, self.finish_tick, self.tick)
        return ticks * self.physics.dt

    def game_score(self) -> FloatArray:
        """Die Punktewertung für Mensch und Computer (identische Formel)."""
        lvl = self.level
        landed = self.status == LANDED
        time_bonus = 10.0 * np.maximum(lvl.par_time - self.elapsed_seconds(), 0.0)
        score = (
            150.0 * self.checkpoints_passed
            + 100.0 * self.capsule_count
            + landed * (1000.0 + time_bonus + 2.0 * self.fuel + 100.0 * self.landing_quality)
        )
        return np.asarray(score, dtype=np.float64)
