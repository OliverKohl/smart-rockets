"""Physikalische Konstanten der Raketen-Simulation.

Alle Längen sind in Pixeln, alle Zeiten in Sekunden. Die y-Achse zeigt nach unten.
Der Winkel 0 bedeutet "Nase nach oben", positive Winkel drehen im Uhrzeigersinn.
"""

from __future__ import annotations

from dataclasses import dataclass

FLYING = 0
CRASHED = 1
LANDED = 2


@dataclass(frozen=True)
class PhysicsParams:
    """Unveränderliche Physik-Parameter, die für Mensch und Computer identisch gelten."""

    dt: float = 1.0 / 60.0
    gravity: float = 90.0
    thrust_accel: float = 240.0
    turn_accel: float = 7.0
    angular_damping: float = 1.5
    max_omega: float = 4.0
    linear_drag: float = 0.1
    fuel_rate: float = 14.0
    rocket_radius: float = 10.0
    capsule_radius: float = 14.0
    capsule_fuel: float = 15.0
    pad_height: float = 12.0
    max_landing_vy: float = 70.0
    max_landing_vx: float = 40.0
    max_landing_angle: float = 0.21
    control_period: int = 3


PHYSICS = PhysicsParams()
