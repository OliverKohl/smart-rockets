"""Training live ansehen: Schwarm, Speedup, Fitnesskurve, Genom-Streifen, MAP-Elites, Level-Raster."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pygame
from numpy.typing import NDArray

from smart_rockets.ga.engine import (
    KIND_CHILD,
    KIND_ELITE,
    KIND_MIGRANT,
    KIND_RESTART,
    GeneticAlgorithm,
)
from smart_rockets.game.app import App, Scene
from smart_rockets.game.render import (
    COLORS,
    LevelRenderer,
    View,
    draw_gene_row,
    draw_line_chart,
    draw_panel,
    text,
)
from smart_rockets.mlops.config import RunConfig, build_problem
from smart_rockets.mlops.tracker import RunTracker
from smart_rockets.sim.constants import CRASHED, LANDED
from smart_rockets.sim.swarm import Swarm

FloatArray = NDArray[np.float64]

SPEEDS = [1, 2, 5, 10, 25, 60, 0]  # Ticks pro Bild; 0 = Turbo (ganze Generation sofort)
MAIN_VIEW = View(0.5, 10.0, 44.0)
THUMB_SCALE = 0.1666
KIND_COLORS = {
    KIND_ELITE: (255, 205, 60),
    KIND_CHILD: (90, 160, 255),
    KIND_MIGRANT: (200, 120, 255),
    KIND_RESTART: (90, 230, 150),
}
KIND_NAMES = {
    KIND_ELITE: "elite",
    KIND_CHILD: "child",
    KIND_MIGRANT: "migrant",
    KIND_RESTART: "restart",
}


@dataclass
class Lineage:
    """Stammbaum eines Kindes für den Genom-Streifen."""

    parent_a: FloatArray
    parent_b: FloatArray
    pre_mutation: FloatArray
    child: FloatArray
    fitness: float
    island: int


class TrainViewScene(Scene):
    """Der genetische Algorithmus im Zeitraffer, Generation für Generation."""

    def __init__(self, app: App, cfg: RunConfig) -> None:
        super().__init__(app)
        self.cfg = cfg
        self.schema, self.evaluator = build_problem(cfg, app.root)
        self.ga = GeneticAlgorithm(self.schema, cfg.ga)
        self.tracker = RunTracker.create(app.root / "runs", f"{cfg.name}-view", cfg.seed)
        self.tracker.write_json("config.json", cfg.raw)
        self.session: Any = None
        self.speed_index = 1
        self.paused = False
        self.step_once = False
        self.focus = 0
        self.renderers: dict[str, LevelRenderer] = {}
        self.parent_pool: FloatArray | None = None
        self.lineage: Lineage | None = None
        self.series: dict[str, list[float]] = {"best": [], "mean": [], "median": []}
        self.quality_series: dict[str, list[float]] = {"landed": [], "diversity": []}
        self.finished = False
        self.saved = False
        self.last_extras: dict[str, float] = {}
        self.time = 0.0
        self.hover_gene: int | None = None
        self.started = time.time()

    def on_enter(self) -> None:
        self.app.res.music("game")

    # ------------------------------------------------------------------ Eingabe

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.MOUSEMOTION:
            x, y = event.pos
            if 664 <= y <= 800 and 10 <= x <= 1430:
                self.hover_gene = int((x - 10) / 1420 * self.schema.length)
            else:
                self.hover_gene = None
            return
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            self._save()
            self.app.pop()
        elif event.key == pygame.K_SPACE:
            self.paused = not self.paused
        elif event.key in (pygame.K_RIGHT, pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.speed_index = min(self.speed_index + 1, len(SPEEDS) - 1)
        elif event.key in (pygame.K_LEFT, pygame.K_MINUS, pygame.K_KP_MINUS):
            self.speed_index = max(self.speed_index - 1, 0)
        elif event.key == pygame.K_n:
            self.step_once = True
            self.paused = False
            self.speed_index = len(SPEEDS) - 1
        elif event.key == pygame.K_TAB and self.session is not None:
            self.focus = (self.focus + 1) % max(len(self.session.swarms), 1)
        elif event.key == pygame.K_s:
            self._save()

    # --------------------------------------------------------------- Simulation

    def update(self, dt: float) -> None:
        self.time += dt
        if self.paused or self.finished:
            return
        if self.session is None:
            self.session = self.evaluator.begin(self.ga.genomes(), self.ga.generation)
            self.focus = min(self.focus, len(self.session.swarms) - 1)
        speed = SPEEDS[self.speed_index]
        if speed == 0:
            budget_end = time.perf_counter() + 0.012
            while not self.session.finished and time.perf_counter() < budget_end:
                self.session.advance(30)
        else:
            self.session.advance(speed)
        if self.session.finished:
            self._finish_generation()

    def _finish_generation(self) -> None:
        assert self.session is not None
        result = self.session.result()
        generation = self.ga.generation
        evaluated = self.ga.population.copy()
        kind, pa, pb, pre = (
            self.ga.kind.copy(),
            self.ga.parent_a.copy(),
            self.ga.parent_b.copy(),
            self.ga.pre_mutation.copy(),
        )
        pool = self.parent_pool
        fitness = result.fitness.reshape(self.cfg.ga.islands, self.cfg.ga.island_size)
        self.evaluator.on_generation_end(generation, result)
        stats = self.ga.tell(result)
        self.last_extras = stats.extras
        self.parent_pool = evaluated
        if pool is not None:
            self.lineage = self._pick_lineage(kind, pa, pb, pre, evaluated, pool, fitness)
        self.series["best"].append(stats.best)
        self.series["mean"].append(stats.mean)
        self.series["median"].append(stats.median)
        self.quality_series["landed"].append(stats.success_mean * 100.0)
        self.quality_series["diversity"].append(stats.diversity * 100.0)
        self.session = None
        self.tracker.write_metrics(self.ga.history)
        if (generation + 1) % 10 == 0:
            self.ga.save_checkpoint(self.tracker.root / "checkpoint")
        if self.ga.generation >= self.cfg.ga.generations:
            self.finished = True
            self._save()
        if self.step_once:
            self.step_once = False
            self.paused = True
            self.speed_index = 1

    def _pick_lineage(
        self,
        kind: NDArray[np.int8],
        pa: NDArray[np.int64],
        pb: NDArray[np.int64],
        pre: FloatArray,
        population: FloatArray,
        pool: FloatArray,
        fitness: FloatArray,
    ) -> Lineage | None:
        masked = np.where((kind == KIND_CHILD) & (pa >= 0), fitness, -np.inf)
        flat = int(np.argmax(masked))
        if not np.isfinite(masked.flat[flat]):
            return None
        isl, idx = divmod(flat, masked.shape[1])
        return Lineage(
            parent_a=pool[isl][pa[isl, idx]],
            parent_b=pool[isl][pb[isl, idx]],
            pre_mutation=pre[isl, idx],
            child=population[isl, idx],
            fitness=float(fitness[isl, idx]),
            island=isl,
        )

    def _save(self) -> None:
        if self.ga.history:
            self.tracker.write_metrics(self.ga.history)
            self.ga.save_checkpoint(self.tracker.root / "checkpoint")
            self.saved = True

    # ------------------------------------------------------------------ Zeichnen

    def _renderer(self, level) -> LevelRenderer:  # type: ignore[no-untyped-def]
        key = level.digest()
        if key not in self.renderers:
            self.renderers[key] = LevelRenderer(level, self.app.res)
        return self.renderers[key]

    @staticmethod
    def _triangle(center: tuple[int, int], angle: float, size: float) -> list[tuple[float, float]]:
        pts = [(0.0, -size * 1.4), (-size, size), (size, size)]
        s, c = math.sin(angle), math.cos(angle)
        return [(center[0] + px * c - py * s, center[1] + px * s + py * c) for px, py in pts]

    def _draw_swarm(
        self, screen: pygame.Surface, swarm: Swarm, view: View, size: float, with_kind: bool
    ) -> None:
        isl, per = self.cfg.ga.islands, self.cfg.ga.island_size
        kinds = self.ga.kind.reshape(isl * per)
        order = np.argsort(kinds == KIND_ELITE)  # Eliten zuletzt (oben)
        for i in order:
            if swarm.status[i] == CRASHED:
                pygame.draw.circle(
                    screen, (70, 74, 90), view.pt(swarm.x[i], swarm.y[i]), max(int(size * 0.6), 1)
                )
                continue
            color = (
                (90, 255, 140)
                if swarm.status[i] == LANDED
                else KIND_COLORS[int(kinds[i])]
                if with_kind
                else (140, 170, 255)
            )
            center = view.pt(swarm.x[i], swarm.y[i])
            if size < 2.5:
                pygame.draw.circle(screen, color, center, 1)
            else:
                pygame.draw.polygon(
                    screen, color, self._triangle(center, float(swarm.angle[i]), size)
                )

    def _draw_header(self, screen: pygame.Surface) -> None:
        speed = SPEEDS[self.speed_index]
        label = "TURBO" if speed == 0 else f"x{speed}"
        gen = self.ga.generation
        total = self.cfg.ga.generations
        text(
            screen,
            f"Training view - {self.cfg.kind}   generation {gen}/{total}   speed {label}"
            + ("   PAUSED" if self.paused else ""),
            (10, 10),
            28,
            COLORS["accent"],
        )
        text(
            screen,
            "Space: pause  Left/Right: speed  N: next generation  Tab: level  S: save  Esc: back",
            (1430, 14),
            20,
            COLORS["dim"],
            right=True,
        )

    def draw(self, screen: pygame.Surface) -> None:
        screen.fill((8, 10, 24))
        self._draw_header(screen)
        session = self.session
        if session is not None:
            focus = min(self.focus, len(session.swarms) - 1)
            swarm = session.swarms[focus]
            self._renderer(swarm.level).draw(screen, MAIN_VIEW, swarm.time, detail=True)
            self._draw_swarm(screen, swarm, MAIN_VIEW, 4.5, True)
            text(
                screen,
                f"{swarm.level.name}   t={swarm.time:4.1f}s   landed {int((swarm.status == LANDED).sum())}  crashed {int((swarm.status == CRASHED).sum())}",
                (14, 48),
                22,
                COLORS["text"],
            )
            self._draw_thumbs(screen, session, focus)
        else:
            pygame.draw.rect(screen, COLORS["panel"], (10, 44, 800, 450))
            if not self.finished:
                text(
                    screen,
                    "preparing next generation...",
                    (410, 270),
                    28,
                    COLORS["dim"],
                    center=True,
                )
        self._draw_charts(screen)
        self._draw_genome_strip(screen)
        if self.finished:
            text(screen, "Training finished", (410, 270), 64, COLORS["good"], center=True)
            text(
                screen,
                f"Saved to runs/{self.tracker.run_id}",
                (410, 330),
                20,
                COLORS["text"],
                center=True,
            )
            text(
                screen,
                "Next: pipeline --run-id <id> --resume --promote",
                (410, 360),
                20,
                COLORS["dim"],
                center=True,
            )

    def _draw_thumbs(self, screen: pygame.Surface, session, focus: int) -> None:  # type: ignore[no-untyped-def]
        swarms = session.swarms
        if len(swarms) <= 1:
            return
        x = 10
        for i, sw in enumerate(swarms[:6]):
            view = View(THUMB_SCALE, float(x), 504.0)
            self._renderer(sw.level).draw(screen, view, sw.time, detail=False)
            self._draw_swarm(screen, sw, view, 1.5, False)
            rect = pygame.Rect(x, 504, int(1600 * THUMB_SCALE), int(900 * THUMB_SCALE))
            pygame.draw.rect(
                screen, COLORS["accent"] if i == focus else COLORS["panel_border"], rect, 2
            )
            text(
                screen,
                f"{int((sw.status == LANDED).sum())} landed",
                (x + 4, 506),
                16,
                COLORS["text"],
            )
            x += rect.w + 6

    def _draw_charts(self, screen: pygame.Surface) -> None:
        draw_line_chart(
            screen,
            pygame.Rect(830, 44, 600, 200),
            {
                "best": ((255, 205, 60), self.series["best"]),
                "mean": ((90, 160, 255), self.series["mean"]),
                "median": ((90, 230, 150), self.series["median"]),
            },
            "Fitness per generation",
        )
        draw_line_chart(
            screen,
            pygame.Rect(830, 252, 600, 120),
            {
                "landed %": ((90, 255, 140), self.quality_series["landed"]),
                "diversity": ((220, 120, 255), self.quality_series["diversity"]),
            },
            "Landing rate (mean %) and gene diversity (x100)",
        )
        info = pygame.Rect(830, 380, 330, 114)
        draw_panel(screen, info, "Population")
        hist = self.ga.history[-1] if self.ga.history else None
        lines = [
            f"{self.cfg.ga.islands} islands x {self.cfg.ga.island_size}",
            f"best island fitness: {max(hist.island_best):.0f}" if hist else "no data yet",
            f"novelty archive: {hist.archive_size}" if hist else "",
            f"restarts (last gen): {hist.restarts}" if hist else "",
        ]
        extras = ", ".join(f"{k}={v:g}" for k, v in self.last_extras.items())
        lines.append(extras)
        for i, line in enumerate(lines):
            text(screen, line, (840, 404 + i * 17), 18, COLORS["text"])
        legend = pygame.Rect(1170, 380, 260, 114)
        draw_panel(screen, legend, "Legend")
        for i, (kind, name) in enumerate(KIND_NAMES.items()):
            pygame.draw.polygon(
                screen, KIND_COLORS[kind], self._triangle((1186, 414 + i * 20), 0.0, 5)
            )
            text(screen, name, (1202, 407 + i * 20), 20, COLORS["text"])
        text(screen, "gray = crashed, green = landed", (1180, 488), 16, COLORS["dim"])
        self._draw_map_elites(screen, pygame.Rect(1170, 504, 260, 150))

    def _draw_map_elites(self, screen: pygame.Surface, rect: pygame.Rect) -> None:
        draw_panel(screen, rect, "MAP-Elites")
        archive = self.ga.map_elites
        if archive is None:
            return
        finite = archive.fitness[np.isfinite(archive.fitness)]
        lo = float(finite.min()) if finite.size else 0.0
        hi = float(finite.max()) if finite.size else 1.0
        n = archive.bins
        cell = min((rect.w - 20) // n, (rect.h - 34) // n)
        for gx in range(n):
            for gy in range(n):
                value = archive.fitness[gx, gy]
                color = (
                    (30, 36, 58)
                    if not np.isfinite(value)
                    else _heat((value - lo) / max(hi - lo, 1e-9))
                )
                pygame.draw.rect(
                    screen,
                    color,
                    (rect.x + 10 + gx * cell, rect.y + 28 + gy * cell, cell - 1, cell - 1),
                )
        text(
            screen,
            f"{archive.filled}/{n * n} cells",
            (rect.right - 90, rect.y + 6),
            16,
            COLORS["dim"],
        )

    def _draw_genome_strip(self, screen: pygame.Surface) -> None:
        rect = pygame.Rect(10, 664, 1420, 138)
        draw_panel(screen, rect, "Best child genome (red frame = mutated gene)")
        lin = self.lineage
        if lin is None:
            text(
                screen,
                "available after the first generation",
                (rect.x + 12, rect.y + 50),
                22,
                COLORS["dim"],
            )
            return
        norm = self.schema.normalize
        rows = [
            ("parent A", lin.parent_a, None),
            ("parent B", lin.parent_b, None),
            ("child", lin.child, np.abs(lin.child - lin.pre_mutation) > 1e-9),
        ]
        for i, (label, genome, marks) in enumerate(rows):
            y = rect.y + 28 + i * 34
            draw_gene_row(
                screen, pygame.Rect(rect.x + 90, y, rect.w - 100, 26), norm(genome), marks
            )
            text(screen, label, (rect.x + 8, y + 5), 20, COLORS["text"])
        if self.hover_gene is not None and 0 <= self.hover_gene < self.schema.length:
            g = self.hover_gene
            text(
                screen,
                f"gene {g}: {self.schema.names[g]}   A={lin.parent_a[g]:.3f}  B={lin.parent_b[g]:.3f}  child={lin.child[g]:.3f}",
                (rect.right - 10, rect.y + 6),
                20,
                COLORS["accent"],
                right=True,
            )
        text(
            screen,
            f"child fitness {lin.fitness:.0f} (island {lin.island})",
            (rect.x + 330, rect.y + 6),
            20,
            COLORS["dim"],
        )


def _heat(v: float) -> tuple[int, int, int]:
    v = min(max(v, 0.0), 1.0)
    return (int(40 + 215 * v), int(60 + 160 * v * v), int(120 * (1 - v)))
