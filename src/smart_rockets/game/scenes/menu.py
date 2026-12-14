"""Hauptmenü: Level wählen, Gegnerstufe wählen, Spiel/Training/Replay starten."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pygame

from smart_rockets.game.app import App, Scene
from smart_rockets.game.render import COLORS, LevelRenderer, View, text
from smart_rockets.mlops.registry import TIERS, Champion
from smart_rockets.sim.generator import generate_level
from smart_rockets.sim.level import Level, load_level


class MenuScene(Scene):
    """Startbildschirm."""

    def __init__(self, app: App) -> None:
        super().__init__(app)
        self.paths = sorted((app.root / "levels" / "campaign").glob("*.toml"))
        self.level_index = 0
        self.tier_index = len(TIERS) - 1
        self.cursor = 0
        self.random_seed = random.randint(0, 99999)
        self.preview: LevelRenderer | None = None
        self.preview_key = ""
        self.time = 0.0

    # --------------------------------------------------------------------- Daten

    @property
    def level_count(self) -> int:
        return len(self.paths) + 1  # last entry: random level

    def current_level(self) -> tuple[str, Level]:
        if self.level_index < len(self.paths):
            path = self.paths[self.level_index]
            return path.stem, load_level(path)
        return f"gen-{self.random_seed}", generate_level(self.random_seed)

    def opponent(self, level_id: str) -> Champion | None:
        return self.app.registry.find_for_level(level_id)

    # ------------------------------------------------------------------ Szene

    def on_enter(self) -> None:
        self.app.res.music("menu")

    def _items(self) -> list[str]:
        level_id, level = self.current_level()
        champion = self.opponent(level_id)
        if champion is None:
            opponent = "none trained yet - solo mode"
        else:
            opponent = f"{champion.kind} {champion.version} ({TIERS[self.tier_index]})"
        return [
            f"Start: {level.name}",
            f"Level  < {self.level_index + 1}/{self.level_count} >",
            f"Opponent: {opponent}",
            "Watch training",
            "Replay last flight",
            "Quit",
        ]

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        items = self._items()
        if event.key in (pygame.K_UP, pygame.K_w):
            self.cursor = (self.cursor - 1) % len(items)
        elif event.key in (pygame.K_DOWN, pygame.K_s):
            self.cursor = (self.cursor + 1) % len(items)
        elif event.key in (pygame.K_LEFT, pygame.K_a):
            self._change(-1)
        elif event.key in (pygame.K_RIGHT, pygame.K_d):
            self._change(1)
        elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
            self._activate()
        elif event.key == pygame.K_ESCAPE:
            self.app.running = False

    def _change(self, delta: int) -> None:
        if self.cursor in (0, 1):
            self.level_index = (self.level_index + delta) % self.level_count
            if self.level_index == len(self.paths):
                self.random_seed = random.randint(0, 99999)
        elif self.cursor == 2:
            self.tier_index = (self.tier_index + delta) % len(TIERS)

    def _activate(self) -> None:
        from smart_rockets.game.scenes.play import PlayScene
        from smart_rockets.game.scenes.replay import load_replay_scene

        level_id, level = self.current_level()
        if self.cursor == 0:
            champion = self.opponent(level_id)
            self.app.push(PlayScene(self.app, level_id, level, champion, TIERS[self.tier_index]))
        elif self.cursor in (1, 2):
            self._change(1)
        elif self.cursor == 3:
            from smart_rockets.game.scenes.train_view import TrainViewScene
            from smart_rockets.mlops.config import load_run_config

            cfg = load_run_config(
                self.app.root / "configs" / "train_autopilot.toml", ["ga.generations=400"]
            )
            self.app.push(TrainViewScene(self.app, cfg))
        elif self.cursor == 4:
            scene = load_replay_scene(self.app)
            if scene is not None:
                self.app.push(scene)
        else:
            self.app.running = False

    def update(self, dt: float) -> None:
        self.time += dt

    def draw(self, screen: pygame.Surface) -> None:
        level_id, level = self.current_level()
        if self.preview_key != level_id:
            self.preview = LevelRenderer(level, self.app.res)
            self.preview_key = level_id
        screen.fill((8, 10, 24))
        assert self.preview is not None
        self.preview.draw(screen, View(0.9, 0, 0), self.time)
        shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        shade.fill((5, 8, 20, 170))
        screen.blit(shade, (0, 0))
        text(screen, "SMART ROCKETS", (720, 110), 96, COLORS["accent"], center=True)
        text(
            screen,
            "human vs. evolved autopilot (genetic algorithm, no machine learning)",
            (720, 165),
            26,
            COLORS["dim"],
            center=True,
        )
        for i, item in enumerate(self._items()):
            color = COLORS["accent"] if i == self.cursor else COLORS["text"]
            label = ("> " if i == self.cursor else "  ") + item
            text(screen, label, (720, 290 + i * 62), 44, color, center=True)
        best = self.app.highscores.best(level_id)
        text(
            screen,
            f"Your best on this level: {best:.0f}",
            (720, 700),
            26,
            COLORS["dim"],
            center=True,
        )
        text(
            screen,
            "Arrows: select/change   Enter: confirm   M: mute   Esc: quit",
            (720, 770),
            22,
            COLORS["dim"],
            center=True,
        )


def replay_path(root: Path) -> Path:
    return root / "saves" / "last_flight.json"


def save_replay(root: Path, data: dict[str, object]) -> None:
    path = replay_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
