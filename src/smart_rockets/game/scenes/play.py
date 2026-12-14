"""Spielszene: Mensch allein (Solo) oder Mensch gegen Computergegner (Duell)."""

from __future__ import annotations

import math
import random

import numpy as np
import pygame

from smart_rockets.agents.human import keys_to_action
from smart_rockets.agents.pilots import Pilot, make_pilot
from smart_rockets.game.app import App, Scene
from smart_rockets.game.render import COLORS, LevelRenderer, RocketSprites, View, draw_panel, text
from smart_rockets.game.scenes.menu import save_replay
from smart_rockets.mlops.registry import Champion
from smart_rockets.planning.analysis import analyze_level
from smart_rockets.sim.constants import CRASHED, FLYING, LANDED, PHYSICS
from smart_rockets.sim.level import Level
from smart_rockets.sim.swarm import Swarm

VIEW = View(0.9, 0.0, 0.0)
COUNTDOWN_SECONDS = 3.0
FINISH_DELAY = 1.4
FAST_FORWARD = 6


class PlayScene(Scene):
    """Ein Flug: Countdown, Flug, Auswertung. Mit ``replay_actions`` wird ein Flug nachgespielt."""

    def __init__(
        self,
        app: App,
        level_id: str,
        level: Level,
        champion: Champion | None,
        tier: str,
        replay_actions: list[int] | None = None,
    ) -> None:
        super().__init__(app)
        self.level_id = level_id
        self.level = level
        self.champion = champion
        self.tier = tier
        self.analysis = analyze_level(level)
        self.renderer = LevelRenderer(level, app.res)
        self.sprites = RocketSprites(app.res)
        self.human = Swarm(level, 1, self.analysis)
        self.ai: Swarm | None = None
        self.pilot: Pilot | None = None
        if champion is not None:
            self.ai = Swarm(level, 1, self.analysis)
            self.pilot = make_pilot(champion.kind, self.ai, champion.genome_array(tier))
        self.replay_actions = replay_actions
        self.recorded: list[int] = []
        self.countdown = COUNTDOWN_SECONDS if replay_actions is None else 1.0
        self.acc = 0.0
        self.finish_timer = 0.0
        self.particles: list[list[float]] = []
        self.thrust_playing = False
        self.last_caps = 0
        self.last_cps = 0
        self.paused = False
        self.last_beep = 99
        self.human_thrust = 0.0
        self.ai_thrust = 0.0

    def on_enter(self) -> None:
        self.app.res.music("game")

    def on_exit(self) -> None:
        self._thrust_sound(False)

    # ------------------------------------------------------------------ Eingaben

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            self._thrust_sound(False)
            self.app.pop()
        elif event.key == pygame.K_p:
            self.paused = not self.paused
        elif event.key == pygame.K_r and self.replay_actions is None:
            self._thrust_sound(False)
            self.app.replace(
                PlayScene(self.app, self.level_id, self.level, self.champion, self.tier)
            )

    def _human_action(self) -> np.ndarray:
        if self.replay_actions is not None:
            tick = self.human.tick
            code = self.replay_actions[tick] if tick < len(self.replay_actions) else 0
            return np.array([[float(code // 3), float(code % 3 - 1)]])
        keys = pygame.key.get_pressed()
        return keys_to_action(
            bool(keys[pygame.K_UP] or keys[pygame.K_w] or keys[pygame.K_SPACE]),
            bool(keys[pygame.K_LEFT] or keys[pygame.K_a]),
            bool(keys[pygame.K_RIGHT] or keys[pygame.K_d]),
        )

    # ---------------------------------------------------------------- Simulation

    @staticmethod
    def _done(swarm: Swarm) -> bool:
        return bool(swarm.status[0] != FLYING) or swarm.tick >= swarm.level.max_ticks

    def _thrust_sound(self, on: bool) -> None:
        sound = self.app.res.sounds.get("thrust")
        if sound is None:
            return
        if on and not self.thrust_playing and not self.app.res.muted:
            sound.set_volume(0.25)
            sound.play(-1)
            self.thrust_playing = True
        elif not on and self.thrust_playing:
            sound.stop()
            self.thrust_playing = False

    def _emit(self, swarm: Swarm, thrust: float) -> None:
        if thrust <= 0.05 or len(self.particles) > 400:
            return
        a = swarm.angle[0]
        px = swarm.x[0] - math.sin(a) * 22
        py = swarm.y[0] + math.cos(a) * 22
        spread = random.uniform(-25, 25)
        speed = 120 + 80 * thrust
        self.particles.append(
            [
                px,
                py,
                swarm.vx[0] - math.sin(a) * speed + spread,
                swarm.vy[0] + math.cos(a) * speed,
                0.45,
            ]
        )

    def _explode(self, swarm: Swarm) -> None:
        for _ in range(60):
            ang = random.uniform(0, math.tau)
            speed = random.uniform(40, 260)
            self.particles.append(
                [
                    swarm.x[0],
                    swarm.y[0],
                    math.cos(ang) * speed,
                    math.sin(ang) * speed,
                    random.uniform(0.4, 1.1),
                ]
            )

    def _tick(self) -> None:
        human_alive = not self._done(self.human)
        if human_alive:
            action = self._human_action()
            if self.replay_actions is None:
                self.recorded.append(int(action[0, 0]) * 3 + int(action[0, 1]) + 1)
            self.human_thrust = float(action[0, 0])
            before = self.human.status[0]
            self.human.step(action)
            if self.human_thrust > 0 and self.human.fuel[0] > 0:
                self._emit(self.human, self.human_thrust)
            self._events(before)
        else:
            self.human_thrust = 0.0
        if self.ai is not None and self.pilot is not None and not self._done(self.ai):
            action = self.pilot.act()
            self.ai_thrust = float(action[0, 0])
            before_ai = self.ai.status[0]
            self.ai.step(action)
            self._emit(self.ai, self.ai_thrust)
            if before_ai == FLYING and self.ai.status[0] == CRASHED:
                self._explode(self.ai)
        else:
            self.ai_thrust = 0.0

    def _events(self, before_status: int) -> None:
        caps = int(self.human.capsule_count[0])
        cps = int(self.human.checkpoints_passed[0])
        if caps > self.last_caps:
            self.app.res.play("capsule")
        if cps > self.last_cps:
            self.app.res.play("checkpoint")
        self.last_caps, self.last_cps = caps, cps
        status = self.human.status[0]
        if before_status == FLYING and status == CRASHED:
            self.app.res.play("crash")
            self._explode(self.human)
        elif before_status == FLYING and status == LANDED:
            self.app.res.play("land")

    def update(self, dt: float) -> None:
        if self.paused:
            return
        for p in self.particles:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[4] -= dt
        self.particles = [p for p in self.particles if p[4] > 0]
        if self.countdown > 0:
            self.countdown -= dt
            whole = int(math.ceil(self.countdown))
            if whole != self.last_beep and whole > 0:
                self.app.res.play("beep")
            self.last_beep = whole
            if self.countdown <= 0:
                self.app.res.play("go")
            return
        human_done = self._done(self.human)
        ai_done = self.ai is None or self._done(self.ai)
        speed = FAST_FORWARD if human_done and not ai_done else 1
        self.acc += dt * speed
        steps = 0
        while self.acc >= PHYSICS.dt and steps < 12:
            self.acc -= PHYSICS.dt
            self._tick()
            steps += 1
        self._thrust_sound(
            self.human_thrust > 0 and not self._done(self.human) and self.human.fuel[0] > 0
        )
        if self._done(self.human) and (self.ai is None or self._done(self.ai)):
            self.finish_timer += dt
            if self.finish_timer >= FINISH_DELAY:
                self._finish()

    def _finish(self) -> None:
        from smart_rockets.game.scenes.results import ResultsScene

        self._thrust_sound(False)
        if self.replay_actions is None:
            self.app.highscores.submit(
                self.level_id,
                float(self.human.game_score()[0]),
                float(self.human.elapsed_seconds()[0]),
            )
            save_replay(
                self.app.root,
                {
                    "level_id": self.level_id,
                    "tier": self.tier,
                    "kind": self.champion.kind if self.champion else None,
                    "key": self.champion.key if self.champion else None,
                    "version": self.champion.version if self.champion else None,
                    "actions": self.recorded,
                },
            )
        self.app.replace(
            ResultsScene(
                self.app,
                self.level_id,
                self.level,
                self.champion,
                self.tier,
                self.human,
                self.ai,
                self.replay_actions is not None,
            )
        )

    # -------------------------------------------------------------------- Zeichnen

    def _hud_block(
        self, screen: pygame.Surface, swarm: Swarm, x: int, label: str, color: tuple[int, int, int]
    ) -> None:
        rect = pygame.Rect(x, 8, 330, 92)
        draw_panel(screen, rect)
        text(screen, label, (x + 10, 12), 24, color)
        text(
            screen,
            f"{swarm.game_score()[0]:6.0f} pts",
            (x + 320, 12),
            24,
            COLORS["text"],
            right=True,
        )
        fuel = float(swarm.fuel[0]) / swarm.level.fuel
        pygame.draw.rect(screen, (40, 46, 70), (x + 10, 42, 310, 12))
        pygame.draw.rect(
            screen,
            COLORS["good"] if fuel > 0.25 else COLORS["bad"],
            (x + 10, 42, int(310 * fuel), 12),
        )
        speed_ok = (
            abs(swarm.vy[0]) <= PHYSICS.max_landing_vy
            and abs(swarm.vx[0]) <= PHYSICS.max_landing_vx
        )
        angle_ok = abs(swarm.angle[0]) <= PHYSICS.max_landing_angle
        text(
            screen,
            f"vx {swarm.vx[0]:5.0f}  vy {swarm.vy[0]:5.0f}",
            (x + 10, 60),
            20,
            COLORS["good"] if speed_ok else COLORS["bad"],
        )
        text(
            screen,
            f"angle {math.degrees(swarm.angle[0]):4.0f}",
            (x + 175, 60),
            20,
            COLORS["good"] if angle_ok else COLORS["bad"],
        )
        text(
            screen,
            f"caps {swarm.capsule_count[0]}/{len(swarm.level.capsules)}  gates {swarm.checkpoints_passed[0]}/{len(swarm.level.checkpoints)}",
            (x + 10, 78),
            18,
            COLORS["dim"],
        )

    def draw(self, screen: pygame.Surface) -> None:
        t = self.human.time
        self.renderer.draw(
            screen, VIEW, t, self.human.collected[0].tolist(), int(self.human.checkpoints_passed[0])
        )
        for px, py, _, _, life in self.particles:
            c = int(255 * min(life / 0.5, 1.0))
            pygame.draw.circle(
                screen, (255, c, max(c // 4, 0)), VIEW.pt(px, py), max(int(3 * VIEW.scale * 1.5), 2)
            )
        if self.ai is not None and self.ai.status[0] != CRASHED:
            self.sprites.draw(
                screen,
                VIEW,
                self.ai.x[0],
                self.ai.y[0],
                self.ai.angle[0],
                "ai",
                self.ai_thrust,
                170,
            )
        if self.human.status[0] != CRASHED:
            self.sprites.draw(
                screen,
                VIEW,
                self.human.x[0],
                self.human.y[0],
                self.human.angle[0],
                "human",
                self.human_thrust if self.human.fuel[0] > 0 else 0.0,
            )
        self._hud_block(screen, self.human, 10, "YOU", COLORS["human"])
        if self.ai is not None and self.champion is not None:
            self._hud_block(screen, self.ai, 1100, f"AI ({self.tier})", COLORS["ai"])
        text(
            screen,
            f"{self.human.elapsed_seconds()[0]:5.1f}s / par {self.level.par_time:.0f}s",
            (720, 14),
            30,
            COLORS["text"],
            center=True,
        )
        text(screen, self.level.name, (720, 44), 24, COLORS["dim"], center=True)
        if self.ai is None:
            text(
                screen,
                "No opponent trained yet: solo mode",
                (720, 70),
                20,
                COLORS["dim"],
                center=True,
            )
        text(
            screen,
            "Up/W/Space: thrust   Left/Right or A/D: rotate   P: pause   R: retry   Esc: menu",
            (720, 792),
            20,
            COLORS["dim"],
            center=True,
        )
        if self.countdown > 0:
            label = str(int(math.ceil(self.countdown)))
            text(screen, label, (720, 400), 220, COLORS["accent"], center=True)
        elif self._done(self.human) and self.ai is not None and not self._done(self.ai):
            text(screen, "Waiting for the AI...", (720, 400), 48, COLORS["ai"], center=True)
        if self.paused:
            text(screen, "PAUSED", (720, 400), 120, COLORS["accent"], center=True)
        status = self.human.status[0]
        if status == CRASHED:
            text(screen, "CRASHED", (720, 330), 90, COLORS["bad"], center=True)
        elif status == LANDED:
            text(screen, "LANDED!", (720, 330), 90, COLORS["good"], center=True)
