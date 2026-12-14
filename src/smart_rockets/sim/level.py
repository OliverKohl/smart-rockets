"""Level-Beschreibung: Wände, Hindernisse, Kapseln, Checkpoints, Wind und Landeplattform."""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from smart_rockets.sim.constants import PHYSICS

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class Obstacle:
    """Ein achsenparalleles Rechteck (Mittelpunkt x/y, volle Breite w und Höhe h).

    kind:
        ``wall``  - statisch,
        ``mover`` - bewegt sich sinusförmig um die Basisposition (amp_x/amp_y),
        ``laser`` - statisch, aber nur während ``duty`` (Anteil) jeder Periode aktiv.
    """

    kind: str
    x: float
    y: float
    w: float
    h: float
    amp_x: float = 0.0
    amp_y: float = 0.0
    period: float = 4.0
    phase: float = 0.0
    duty: float = 1.0


@dataclass(frozen=True)
class WindZone:
    """Rechteckige Zone mit konstanter Zusatzbeschleunigung (fx, fy)."""

    x: float
    y: float
    w: float
    h: float
    fx: float
    fy: float


class ObstacleSet:
    """Vektorisierte Sicht auf alle Hindernisse eines Levels (Position und Aktivität pro Zeit)."""

    def __init__(self, obstacles: tuple[Obstacle, ...]) -> None:
        self.count = len(obstacles)
        f = np.float64
        self.base_x = np.array([o.x for o in obstacles], dtype=f)
        self.base_y = np.array([o.y for o in obstacles], dtype=f)
        self.half_w = np.array([o.w / 2 for o in obstacles], dtype=f)
        self.half_h = np.array([o.h / 2 for o in obstacles], dtype=f)
        self.amp_x = np.array([o.amp_x for o in obstacles], dtype=f)
        self.amp_y = np.array([o.amp_y for o in obstacles], dtype=f)
        self.period = np.array([max(o.period, 1e-6) for o in obstacles], dtype=f)
        self.phase = np.array([o.phase for o in obstacles], dtype=f)
        self.duty = np.array([o.duty for o in obstacles], dtype=f)
        self.is_laser = np.array([o.kind == "laser" for o in obstacles], dtype=np.bool_)

    def state_at(self, t: float | FloatArray) -> tuple[FloatArray, FloatArray, BoolArray]:
        """Liefert (Mittelpunkt x, Mittelpunkt y, aktiv) aller Hindernisse zur Zeit ``t``.

        ``t`` ist entweder ein Skalar oder ein Array der Form (n, 1); dann haben die
        Ergebnisse die Form (n, Hindernisse).
        """
        osc = np.sin(2.0 * np.pi * (t / self.period + self.phase))
        cx = self.base_x + self.amp_x * osc
        cy = self.base_y + self.amp_y * osc
        cycle = (t / self.period + self.phase) % 1.0
        active = np.where(self.is_laser, cycle < self.duty, True)
        return cx, cy, active


@dataclass(frozen=True)
class Level:
    """Ein vollständiger Parcours."""

    name: str
    start: tuple[float, float]
    pad_x: float
    pad_y: float
    pad_w: float
    obstacles: tuple[Obstacle, ...] = ()
    capsules: tuple[tuple[float, float], ...] = ()
    checkpoints: tuple[tuple[float, float, float], ...] = ()
    wind: tuple[WindZone, ...] = ()
    width: float = 1600.0
    height: float = 900.0
    par_time: float = 20.0
    max_time: float = 45.0
    fuel: float = 100.0

    @cached_property
    def obstacle_set(self) -> ObstacleSet:
        return ObstacleSet(self.obstacles)

    @property
    def max_ticks(self) -> int:
        return int(round(self.max_time / PHYSICS.dt))

    @property
    def pad_center(self) -> tuple[float, float]:
        """Mittelpunkt des Plattform-Rechtecks."""
        return (self.pad_x, self.pad_y + PHYSICS.pad_height / 2)

    def digest(self) -> str:
        """Stabiler Hash der Level-Definition (für Manifeste und Level-Sets)."""
        return hashlib.sha256(level_to_toml(self).encode("utf-8")).hexdigest()[:16]


def _fmt(value: float) -> str:
    return repr(round(float(value), 4))


def level_to_toml(level: Level) -> str:
    """Serialisiert ein Level deterministisch als TOML-Text."""
    lines = [
        f'name = "{level.name}"',
        f"width = {_fmt(level.width)}",
        f"height = {_fmt(level.height)}",
        f"par_time = {_fmt(level.par_time)}",
        f"max_time = {_fmt(level.max_time)}",
        f"fuel = {_fmt(level.fuel)}",
        "",
        "[start]",
        f"x = {_fmt(level.start[0])}",
        f"y = {_fmt(level.start[1])}",
        "",
        "[pad]",
        f"x = {_fmt(level.pad_x)}",
        f"y = {_fmt(level.pad_y)}",
        f"w = {_fmt(level.pad_w)}",
    ]
    for o in level.obstacles:
        lines += [
            "",
            "[[obstacles]]",
            f'kind = "{o.kind}"',
            f"x = {_fmt(o.x)}",
            f"y = {_fmt(o.y)}",
            f"w = {_fmt(o.w)}",
            f"h = {_fmt(o.h)}",
            f"amp_x = {_fmt(o.amp_x)}",
            f"amp_y = {_fmt(o.amp_y)}",
            f"period = {_fmt(o.period)}",
            f"phase = {_fmt(o.phase)}",
            f"duty = {_fmt(o.duty)}",
        ]
    for cx, cy in level.capsules:
        lines += ["", "[[capsules]]", f"x = {_fmt(cx)}", f"y = {_fmt(cy)}"]
    for kx, ky, kr in level.checkpoints:
        lines += ["", "[[checkpoints]]", f"x = {_fmt(kx)}", f"y = {_fmt(ky)}", f"r = {_fmt(kr)}"]
    for z in level.wind:
        lines += [
            "",
            "[[wind]]",
            f"x = {_fmt(z.x)}",
            f"y = {_fmt(z.y)}",
            f"w = {_fmt(z.w)}",
            f"h = {_fmt(z.h)}",
            f"fx = {_fmt(z.fx)}",
            f"fy = {_fmt(z.fy)}",
        ]
    return "\n".join(lines) + "\n"


def level_from_dict(data: dict[str, Any]) -> Level:
    """Erzeugt ein Level aus einem geparsten TOML-Dictionary."""
    obstacles = tuple(Obstacle(**o) for o in data.get("obstacles", []))
    capsules = tuple((float(c["x"]), float(c["y"])) for c in data.get("capsules", []))
    checkpoints = tuple(
        (float(c["x"]), float(c["y"]), float(c["r"])) for c in data.get("checkpoints", [])
    )
    wind = tuple(WindZone(**w) for w in data.get("wind", []))
    return Level(
        name=str(data["name"]),
        start=(float(data["start"]["x"]), float(data["start"]["y"])),
        pad_x=float(data["pad"]["x"]),
        pad_y=float(data["pad"]["y"]),
        pad_w=float(data["pad"]["w"]),
        obstacles=obstacles,
        capsules=capsules,
        checkpoints=checkpoints,
        wind=wind,
        width=float(data.get("width", 1600.0)),
        height=float(data.get("height", 900.0)),
        par_time=float(data.get("par_time", 20.0)),
        max_time=float(data.get("max_time", 45.0)),
        fuel=float(data.get("fuel", 100.0)),
    )


def level_from_toml(text: str) -> Level:
    return level_from_dict(tomllib.loads(text))


def load_level(path: str | Path) -> Level:
    """Lädt ein Level aus einer TOML-Datei."""
    return level_from_toml(Path(path).read_text(encoding="utf-8"))


def save_level(level: Level, path: str | Path) -> None:
    Path(path).write_text(level_to_toml(level), encoding="utf-8")
