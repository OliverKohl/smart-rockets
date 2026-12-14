"""Piloten: einheitliche Schnittstelle, mit der das Spiel einen Computergegner fliegen lässt."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from smart_rockets.agents.autopilot import AutopilotController, AutopilotParams, autopilot_schema
from smart_rockets.agents.flightplan import expand_actions
from smart_rockets.planning.analysis import analyze_level
from smart_rockets.sim.swarm import Swarm

FloatArray = NDArray[np.float64]


class Pilot(Protocol):
    """Liefert pro Tick die Aktion (1, 2) für einen ``Swarm`` mit einer Rakete."""

    def act(self) -> FloatArray: ...


class AutopilotPilot:
    """Closed-Loop-Pilot (Typ B) mit evolvierten Konstanten."""

    def __init__(self, swarm: Swarm, genome: FloatArray) -> None:
        params = AutopilotParams.from_genomes(autopilot_schema(), genome[None, :])
        self.controller = AutopilotController(swarm, analyze_level(swarm.level), params)

    def act(self) -> FloatArray:
        return self.controller.act()


class FlightPlanPilot:
    """Open-Loop-Pilot (Typ A): spielt den evolvierten Flugplan blind ab."""

    def __init__(self, swarm: Swarm, genome: FloatArray) -> None:
        self.swarm = swarm
        self.table = expand_actions(genome[None, :], swarm.level.max_ticks)

    def act(self) -> FloatArray:
        tick = self.swarm.tick
        if tick >= self.table.shape[1]:
            return np.zeros((1, 2))
        return np.asarray(self.table[:, tick, :])


def make_pilot(kind: str, swarm: Swarm, genome: FloatArray) -> Pilot:
    if kind == "autopilot":
        return AutopilotPilot(swarm, genome)
    if kind == "flightplan":
        return FlightPlanPilot(swarm, genome)
    raise ValueError(f"unknown pilot kind: {kind}")
