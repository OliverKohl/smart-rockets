"""Anwendung: Fenster, Szenen-Stapel und Hauptschleife."""

from __future__ import annotations

from pathlib import Path

import pygame

from smart_rockets.game.highscores import HighScores
from smart_rockets.game.render import reset_fonts
from smart_rockets.game.resources import Resources
from smart_rockets.mlops.registry import Registry

WINDOW_SIZE = (1440, 810)
FPS = 60


class Scene:
    """Basisklasse aller Szenen."""

    def __init__(self, app: App) -> None:
        self.app = app

    def on_enter(self) -> None:
        return None

    def handle_event(self, event: pygame.event.Event) -> None:
        return None

    def update(self, dt: float) -> None:
        return None

    def draw(self, screen: pygame.Surface) -> None:
        return None


class App:
    """Hält gemeinsame Ressourcen und führt die oberste Szene aus."""

    def __init__(self, root: Path, headless: bool = False) -> None:
        pygame.init()
        reset_fonts()
        pygame.display.set_caption("Smart Rockets")
        flags = pygame.SCALED | pygame.RESIZABLE
        self.screen = pygame.display.set_mode(WINDOW_SIZE, flags)
        self.clock = pygame.time.Clock()
        self.root = root
        self.res = Resources(root)
        pygame.display.set_icon(self.res.image("icon"))
        self.registry = Registry(root / "models")
        self.highscores = HighScores(root)
        self.scenes: list[Scene] = []
        self.running = True
        self.headless = headless

    @property
    def scene(self) -> Scene:
        return self.scenes[-1]

    def push(self, scene: Scene) -> None:
        self.scenes.append(scene)
        scene.on_enter()

    def replace(self, scene: Scene) -> None:
        if self.scenes:
            self.scenes.pop()
        self.push(scene)

    def pop(self) -> None:
        self.scenes.pop()
        if not self.scenes:
            self.running = False
        else:
            self.scene.on_enter()

    def run(self, max_frames: int | None = None) -> None:
        frames = 0
        while self.running and self.scenes:
            dt = min(self.clock.tick(FPS) / 1000.0, 0.1)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_m:
                    self.res.toggle_mute()
                else:
                    self.scene.handle_event(event)
            if not self.running or not self.scenes:
                break
            self.scene.update(dt)
            self.scene.draw(self.screen)
            pygame.display.flip()
            frames += 1
            if max_frames is not None and frames >= max_frames:
                return
        pygame.quit()


def run_game(root: Path) -> int:
    from smart_rockets.game.scenes.menu import MenuScene

    app = App(root)
    app.push(MenuScene(app))
    app.run()
    return 0


def run_training_view(root: Path, config_path: Path, overrides: list[str]) -> int:
    from smart_rockets.game.scenes.train_view import TrainViewScene
    from smart_rockets.mlops.config import load_run_config

    cfg = load_run_config(config_path, overrides)
    app = App(root)
    app.push(TrainViewScene(app, cfg))
    app.run()
    return 0
