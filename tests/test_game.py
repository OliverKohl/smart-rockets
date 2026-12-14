"""Headless smoke tests of the pygame layer."""

from __future__ import annotations

import shutil

import numpy as np
import pygame
import pytest

from smart_rockets.agents.autopilot import autopilot_schema
from smart_rockets.game.app import App
from smart_rockets.game.scenes.menu import MenuScene
from smart_rockets.game.scenes.play import PlayScene
from smart_rockets.game.scenes.train_view import TrainViewScene
from smart_rockets.mlops.config import load_run_config
from smart_rockets.mlops.registry import Champion
from smart_rockets.sim.level import load_level


@pytest.fixture()
def app(root):
    a = App(root, headless=True)
    yield a
    pygame.quit()


def test_menu_renders(app) -> None:
    app.push(MenuScene(app))
    app.run(max_frames=3)


def test_solo_and_duel_play_through(app, root) -> None:
    level = load_level(root / "levels/campaign/01_first_flight.toml")
    schema = autopilot_schema()
    genome = schema.random(np.random.Generator(np.random.PCG64(0)), 1)[0].tolist()
    champion = Champion("autopilot", "default", genome, schema.fingerprint(), schema.names)
    for opponent in (None, champion):
        app.scenes = []
        app.running = True
        scene = PlayScene(app, "01_first_flight", level, opponent, "expert")
        scene.countdown = 0.0
        app.push(scene)
        app.run(max_frames=2500)
        assert scene.human.tick > 0 or opponent is None or scene.ai is not None


def test_train_view_runs_generations(app, root) -> None:
    cfg = load_run_config(
        root / "configs/smoke.toml",
        ["ga.island_size=8", "ga.islands=2", "ga.generations=2", "eval.levels_per_generation=2"],
    )
    scene = TrainViewScene(app, cfg)
    scene.speed_index = 6
    app.push(scene)
    app.run(max_frames=600)
    assert scene.ga.generation >= 1
    shutil.rmtree(scene.tracker.root, ignore_errors=True)
