"""Erzeugt die handgebauten Kampagnen-Levels als TOML-Dateien in ``levels/campaign/``.

Aufruf: ``python tools/make_campaign.py``
"""

from __future__ import annotations

from pathlib import Path

from smart_rockets.sim.constants import PHYSICS
from smart_rockets.sim.level import Level, Obstacle, WindZone, save_level

H = 900.0
PAD_W = 140.0
START_HOVER = 70.0


def ledge(x: float, top: float, width: float = 220.0) -> Obstacle:
    return Obstacle("wall", x, (top + H) / 2, width, H - top)


def floor_pillar(x: float, height: float, width: float = 80.0) -> Obstacle:
    return Obstacle("wall", x, H - height / 2, width, height)


def ceiling_pillar(x: float, height: float, width: float = 80.0) -> Obstacle:
    return Obstacle("wall", x, height / 2, width, height)


def mover_y(x: float, y: float, amp: float, period: float, phase: float) -> Obstacle:
    return Obstacle("mover", x, y, 60.0, 130.0, amp_y=amp, period=period, phase=phase)


def mover_x(x: float, y: float, amp: float, period: float, phase: float) -> Obstacle:
    return Obstacle("mover", x, y, 130.0, 50.0, amp_x=amp, period=period, phase=phase)


def laser(
    x: float, y: float, height: float, period: float, phase: float, duty: float = 0.5
) -> Obstacle:
    return Obstacle("laser", x, y, 14.0, height, period=period, phase=phase, duty=duty)


def base(
    name: str,
    start_top: float,
    pad_top: float,
    extra: list[Obstacle],
    *,
    start_x: float = 160.0,
    pad_x: float = 1440.0,
    capsules: tuple[tuple[float, float], ...] = (),
    checkpoints: tuple[tuple[float, float, float], ...] = (),
    wind: tuple[WindZone, ...] = (),
    par_time: float = 16.0,
    max_time: float = 45.0,
) -> Level:
    obstacles = [ledge(start_x, start_top), ledge(pad_x, pad_top + PHYSICS.pad_height), *extra]
    return Level(
        name=name,
        start=(start_x, start_top - START_HOVER),
        pad_x=pad_x,
        pad_y=pad_top,
        pad_w=PAD_W,
        obstacles=tuple(obstacles),
        capsules=capsules,
        checkpoints=checkpoints,
        wind=wind,
        par_time=par_time,
        max_time=max_time,
    )


def campaign() -> list[Level]:
    return [
        base("First Flight", 760, 760, [], capsules=((800, 580),), par_time=13, max_time=40),
        base(
            "Single Pillar",
            760,
            700,
            [floor_pillar(800, 420)],
            capsules=((800, 330), (1110, 560)),
            par_time=16,
            max_time=40,
        ),
        base(
            "Slalom",
            780,
            780,
            [floor_pillar(520, 450), ceiling_pillar(900, 480), floor_pillar(1220, 420)],
            capsules=((520, 250), (1220, 330)),
            par_time=20,
            max_time=45,
        ),
        base(
            "Gates",
            740,
            720,
            [floor_pillar(760, 500)],
            capsules=((1000, 650),),
            checkpoints=((500, 420, 46.0), (1060, 250, 46.0)),
            par_time=22,
            max_time=50,
        ),
        base(
            "Pendulum",
            760,
            760,
            [
                mover_y(600, 430, 150, 4.0, 0.0),
                mover_y(900, 430, 150, 4.0, 0.33),
                mover_y(1200, 430, 150, 4.0, 0.66),
            ],
            capsules=((900, 200), (1200, 640)),
            par_time=22,
            max_time=50,
        ),
        base(
            "Laser Corridor",
            780,
            740,
            [
                ceiling_pillar(700, 420),
                laser(600, 640, 320, 3.0, 0.0),
                laser(1000, 600, 360, 3.0, 0.5),
                floor_pillar(1200, 380),
            ],
            capsules=((850, 700), (1200, 200)),
            par_time=24,
            max_time=55,
        ),
        base(
            "Windy Canyon",
            760,
            700,
            [floor_pillar(600, 440), ceiling_pillar(1000, 430)],
            capsules=((600, 230), (1000, 640), (800, 430)),
            wind=(WindZone(x=800.0, y=450.0, w=500.0, h=800.0, fx=42.0, fy=0.0),),
            par_time=24,
            max_time=55,
        ),
        base(
            "Gauntlet",
            780,
            760,
            [
                floor_pillar(480, 430),
                ceiling_pillar(780, 460),
                floor_pillar(1100, 420),
                mover_x(900, 560, 110, 4.5, 0.2),
                mover_y(1260, 300, 130, 3.6, 0.6),
                laser(650, 650, 300, 3.2, 0.1),
            ],
            capsules=((480, 230), (800, 700), (1260, 560)),
            checkpoints=((650, 330, 46.0), (1130, 230, 46.0)),
            wind=(WindZone(x=1200.0, y=450.0, w=300.0, h=800.0, fx=-30.0, fy=0.0),),
            par_time=32,
            max_time=70,
        ),
    ]


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "levels" / "campaign"
    out.mkdir(parents=True, exist_ok=True)
    for i, level in enumerate(campaign(), start=1):
        slug = level.name.lower().replace(" ", "_")
        save_level(level, out / f"{i:02d}_{slug}.toml")
        print("wrote", out / f"{i:02d}_{slug}.toml")


if __name__ == "__main__":
    main()
