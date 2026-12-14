"""Ergebnisbildschirm: Aufschlüsselung der Wertung, Mensch gegen Computer."""

from __future__ import annotations

import pygame

from smart_rockets.game.app import App, Scene
from smart_rockets.game.render import COLORS, draw_panel, text
from smart_rockets.mlops.registry import Champion
from smart_rockets.sim.constants import CRASHED, LANDED
from smart_rockets.sim.level import Level
from smart_rockets.sim.swarm import Swarm


def _row(swarm: Swarm) -> dict[str, str]:
    status = {LANDED: "landed", CRASHED: "crashed"}.get(int(swarm.status[0]), "timeout")
    return {
        "Result": status,
        "Time": f"{swarm.elapsed_seconds()[0]:.1f} s",
        "Checkpoints": f"{swarm.checkpoints_passed[0]}/{len(swarm.level.checkpoints)}",
        "Capsules": f"{swarm.capsule_count[0]}/{len(swarm.level.capsules)}",
        "Fuel left": f"{swarm.fuel[0]:.0f}",
        "Landing quality": f"{swarm.landing_quality[0] * 100:.0f} %",
        "Score": f"{swarm.game_score()[0]:.0f}",
    }


class ResultsScene(Scene):
    """Zeigt Wertung und Sieger."""

    def __init__(
        self,
        app: App,
        level_id: str,
        level: Level,
        champion: Champion | None,
        tier: str,
        human: Swarm,
        ai: Swarm | None,
        was_replay: bool,
    ) -> None:
        super().__init__(app)
        self.level_id, self.level, self.champion, self.tier = level_id, level, champion, tier
        self.human, self.ai, self.was_replay = human, ai, was_replay

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        from smart_rockets.game.scenes.play import PlayScene
        from smart_rockets.game.scenes.replay import load_replay_scene

        if event.key == pygame.K_r:
            self.app.replace(
                PlayScene(self.app, self.level_id, self.level, self.champion, self.tier)
            )
        elif event.key == pygame.K_v:
            scene = load_replay_scene(self.app)
            if scene is not None:
                self.app.replace(scene)
        elif event.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_SPACE):
            self.app.pop()

    def _winner(self) -> tuple[str, tuple[int, int, int]]:
        if self.ai is None:
            return "Solo flight", COLORS["accent"]
        h, a = float(self.human.game_score()[0]), float(self.ai.game_score()[0])
        if abs(h - a) < 1e-9:
            h_t, a_t = float(self.human.elapsed_seconds()[0]), float(self.ai.elapsed_seconds()[0])
            return (
                ("YOU WIN (faster)", COLORS["good"])
                if h_t < a_t
                else ("AI WINS (faster)", COLORS["ai"])
            )
        return ("YOU WIN!", COLORS["good"]) if h > a else ("AI WINS", COLORS["ai"])

    def draw(self, screen: pygame.Surface) -> None:
        screen.fill((8, 10, 24))
        label, color = self._winner()
        text(screen, label, (720, 110), 100, color, center=True)
        text(screen, self.level.name, (720, 175), 32, COLORS["dim"], center=True)
        human_rows = _row(self.human)
        ai_rows = _row(self.ai) if self.ai is not None else None
        panel = pygame.Rect(320, 220, 800, 440)
        draw_panel(screen, panel)
        text(screen, "YOU", (600, 238), 34, COLORS["human"], center=True)
        if ai_rows is not None:
            text(screen, f"AI ({self.tier})", (900, 238), 34, COLORS["ai"], center=True)
        for i, key in enumerate(human_rows):
            y = 290 + i * 52
            text(screen, key, (350, y), 30, COLORS["dim"])
            text(screen, human_rows[key], (600, y), 32, COLORS["text"], center=True)
            if ai_rows is not None:
                text(screen, ai_rows[key], (900, y), 32, COLORS["text"], center=True)
        best = self.app.highscores.best(self.level_id)
        text(
            screen,
            f"Your best on this level: {best:.0f}",
            (720, 690),
            28,
            COLORS["accent"],
            center=True,
        )
        text(
            screen,
            "R: retry    V: replay    Enter/Esc: menu",
            (720, 770),
            26,
            COLORS["dim"],
            center=True,
        )
