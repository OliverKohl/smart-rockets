"""Physics, level IO, generator and planning."""

from __future__ import annotations

import numpy as np

from smart_rockets.planning.analysis import analyze_level
from smart_rockets.sim.constants import CRASHED, FLYING, PHYSICS
from smart_rockets.sim.generator import LEVEL_SETS, difficulty_for_seed, generate_level
from smart_rockets.sim.level import level_from_toml, level_to_toml, load_level
from smart_rockets.sim.swarm import Swarm


def idle(n: int) -> np.ndarray:
    return np.zeros((n, 2))


def test_free_fall_is_deterministic_and_gravity_pulls_down(root) -> None:
    level = load_level(root / "levels/campaign/01_first_flight.toml")
    a, b = Swarm(level, 3), Swarm(level, 3)
    for _ in range(20):
        a.step(idle(3))
        b.step(idle(3))
    assert np.array_equal(a.y, b.y)
    assert (a.vy > 0).all()
    assert (a.y > level.start[1] - 1e-9).all()


def test_idle_rocket_eventually_crashes(root) -> None:
    level = load_level(root / "levels/campaign/01_first_flight.toml")
    sw = Swarm(level, 2)
    for _ in range(level.max_ticks):
        sw.step(idle(2))
        if sw.all_done:
            break
    assert (sw.status == CRASHED).all() or (sw.status != FLYING).all()


def test_thrust_consumes_fuel(root) -> None:
    level = load_level(root / "levels/campaign/01_first_flight.toml")
    sw = Swarm(level, 1)
    act = np.array([[1.0, 0.0]])
    for _ in range(30):
        sw.step(act)
    assert sw.fuel[0] < level.fuel
    assert sw.vy[0] < PHYSICS.gravity * 30 * PHYSICS.dt


def test_level_toml_roundtrip(root) -> None:
    for seed in range(5):
        level = generate_level(seed)
        again = level_from_toml(level_to_toml(level))
        assert again.digest() == level.digest()


def test_generator_levels_are_solvable_and_cached() -> None:
    for seed in (0, 1, 2, 3, 4, 1000, 2000):
        level = generate_level(seed)
        assert analyze_level(level).solvable
        assert generate_level(seed) is level


def test_level_sets_are_disjoint() -> None:
    sets = [set(LEVEL_SETS[k].seeds) for k in ("train", "validation", "test")]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert {difficulty_for_seed(s) for s in range(10)} == {1, 2, 3, 4, 5}


def test_campaign_levels_are_solvable(root) -> None:
    paths = sorted((root / "levels/campaign").glob("*.toml"))
    assert len(paths) >= 8
    for path in paths:
        assert analyze_level(load_level(path)).solvable, path.name
