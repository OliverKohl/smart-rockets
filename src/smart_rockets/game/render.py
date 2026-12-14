"""Zeichenfunktionen: Welt, Raketen, Diagramme und Text (alles in Weltkoordinaten über ``View``)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pygame
from numpy.typing import NDArray

from smart_rockets.game.resources import Resources
from smart_rockets.sim.constants import PHYSICS
from smart_rockets.sim.level import Level

FloatArray = NDArray[np.float64]

COLORS = {
    "text": (235, 238, 245),
    "dim": (140, 148, 170),
    "panel": (18, 22, 38),
    "panel_border": (60, 70, 105),
    "accent": (255, 190, 60),
    "good": (80, 220, 130),
    "bad": (240, 90, 80),
    "human": (255, 150, 90),
    "ai": (100, 160, 255),
    "wall": (74, 66, 88),
    "laser": (255, 70, 90),
    "mover": (210, 120, 70),
    "wind": (120, 200, 255),
}

_FONTS: dict[int, pygame.font.Font] = {}


def font(size: int) -> pygame.font.Font:
    if size not in _FONTS:
        _FONTS[size] = pygame.font.Font(None, size)
    return _FONTS[size]


def reset_fonts() -> None:
    """Verwirft zwischengespeicherte Schriften (nötig nach ``pygame.quit()``)."""
    _FONTS.clear()


def text(
    surface: pygame.Surface,
    message: str,
    pos: tuple[int, int],
    size: int = 24,
    color: tuple[int, int, int] = COLORS["text"],
    center: bool = False,
    right: bool = False,
) -> pygame.Rect:
    img = font(size).render(message, True, color)
    rect = img.get_rect()
    if center:
        rect.center = pos
    elif right:
        rect.topright = pos
    else:
        rect.topleft = pos
    surface.blit(img, rect)
    return rect


@dataclass(frozen=True)
class View:
    """Abbildung Weltkoordinaten -> Bildschirm."""

    scale: float
    ox: float
    oy: float

    def pt(self, x: float, y: float) -> tuple[int, int]:
        return (int(self.ox + x * self.scale), int(self.oy + y * self.scale))

    def length(self, value: float) -> int:
        return max(int(value * self.scale), 1)


class LevelRenderer:
    """Zeichnet ein Level; statische Teile werden einmal pro Skalierung vorgerendert."""

    def __init__(self, level: Level, res: Resources) -> None:
        self.level = level
        self.res = res
        self._static: dict[float, pygame.Surface] = {}

    def _build_static(self, scale: float) -> pygame.Surface:
        lvl = self.level
        size = (int(lvl.width * scale), int(lvl.height * scale))
        surf = pygame.transform.smoothscale(self.res.image("background"), size).convert()
        tile = self.res.image("wall_tile")
        for o in lvl.obstacles:
            if o.kind != "wall":
                continue
            rect = pygame.Rect(
                int((o.x - o.w / 2) * scale),
                int((o.y - o.h / 2) * scale),
                max(int(o.w * scale), 1),
                max(int(o.h * scale), 1),
            )
            clip = surf.get_clip()
            surf.set_clip(rect)
            for ty in range(rect.top, rect.bottom, tile.get_height()):
                for tx in range(rect.left, rect.right, tile.get_width()):
                    surf.blit(tile, (tx, ty))
            surf.set_clip(clip)
            pygame.draw.rect(surf, (140, 130, 165), rect, 2)
        for z in lvl.wind:
            area = pygame.Surface(
                (max(int(z.w * scale), 1), max(int(z.h * scale), 1)), pygame.SRCALPHA
            )
            area.fill((120, 200, 255, 22))
            surf.blit(area, (int((z.x - z.w / 2) * scale), int((z.y - z.h / 2) * scale)))
        pad_w = int(lvl.pad_w * scale)
        pad_img = self.res.image("pad", (pad_w, max(int(PHYSICS.pad_height * scale), 4)))
        surf.blit(pad_img, (int((lvl.pad_x - lvl.pad_w / 2) * scale), int(lvl.pad_y * scale)))
        return surf

    def draw(
        self,
        surface: pygame.Surface,
        view: View,
        t: float,
        collected: Sequence[bool] | None = None,
        checkpoints_passed: int = 0,
        detail: bool = True,
    ) -> None:
        lvl = self.level
        static = self._static.get(view.scale)
        if static is None:
            static = self._build_static(view.scale)
            self._static[view.scale] = static
        surface.blit(static, (int(view.ox), int(view.oy)))
        if not detail:
            self._draw_dynamic(surface, view, t)
            return
        for z in lvl.wind:
            self._draw_wind_arrows(surface, view, z, t)
        self._draw_dynamic(surface, view, t)
        capsule = self.res.image("capsule", (max(view.length(34), 6), max(view.length(34), 6)))
        for i, (cx, cy) in enumerate(lvl.capsules):
            if collected is not None and i < len(collected) and collected[i]:
                continue
            bob = math.sin(t * 3 + i) * 3
            rect = capsule.get_rect(center=view.pt(cx, cy + bob))
            surface.blit(capsule, rect)
        for k, (kx, ky, kr) in enumerate(lvl.checkpoints):
            done = k < checkpoints_passed
            color = COLORS["good"] if done else COLORS["accent"]
            pulse = 1.0 + 0.06 * math.sin(t * 4 + k)
            pygame.draw.circle(
                surface,
                color,
                view.pt(kx, ky),
                max(int(kr * view.scale * pulse), 3),
                2 if done else 3,
            )
            text(
                surface,
                str(k + 1),
                view.pt(kx, ky),
                max(int(26 * view.scale * 1.5), 14),
                color,
                center=True,
            )

    def _draw_wind_arrows(self, surface: pygame.Surface, view: View, z: object, t: float) -> None:
        from smart_rockets.sim.level import WindZone

        assert isinstance(z, WindZone)
        direction = 1 if z.fx >= 0 else -1
        for i in range(5):
            y = z.y - z.h / 2 + (i + 0.5) * z.h / 5
            phase = ((t * 60 + i * 37) % 120) / 120.0
            x = z.x - z.w / 2 + phase * z.w if direction > 0 else z.x + z.w / 2 - phase * z.w
            a = view.pt(x, y)
            b = view.pt(x + direction * 24, y)
            pygame.draw.line(surface, (120, 200, 255), a, b, 2)
            pygame.draw.polygon(
                surface,
                (120, 200, 255),
                [b, (b[0] - direction * 6, b[1] - 4), (b[0] - direction * 6, b[1] + 4)],
            )

    def _draw_dynamic(self, surface: pygame.Surface, view: View, t: float) -> None:
        oset = self.level.obstacle_set
        if oset.count == 0:
            return
        cx, cy, active = oset.state_at(t)
        for i, o in enumerate(self.level.obstacles):
            if o.kind == "wall":
                continue
            rect = pygame.Rect(0, 0, view.length(o.w), view.length(o.h))
            rect.center = view.pt(float(cx[i]), float(cy[i]))
            if o.kind == "mover":
                pygame.draw.rect(surface, COLORS["mover"], rect, border_radius=4)
                pygame.draw.rect(surface, (255, 200, 150), rect, 2, border_radius=4)
            elif active[i]:
                pygame.draw.rect(surface, COLORS["laser"], rect)
                glow = rect.inflate(8, 0)
                pygame.draw.rect(surface, (255, 150, 160), glow, 1)
            else:
                pygame.draw.rect(surface, (90, 40, 55), rect, 1)


class RocketSprites:
    """Gecachte, rotierte Raketen-Sprites."""

    def __init__(self, res: Resources) -> None:
        self.res = res
        self._cache: dict[tuple[str, int, int], pygame.Surface] = {}

    def draw(
        self,
        surface: pygame.Surface,
        view: View,
        x: float,
        y: float,
        angle: float,
        kind: str,
        thrusting: float = 0.0,
        alpha: int = 255,
    ) -> None:
        height = max(view.length(46), 6)
        width = max(int(height * 48 / 72), 4)
        bucket = int(round(math.degrees(angle) / 3.0))
        key = (kind, height, bucket)
        sprite = self._cache.get(key)
        if sprite is None:
            base = self.res.image(f"rocket_{kind}", (width, height))
            sprite = pygame.transform.rotate(base, -bucket * 3.0)
            self._cache[key] = sprite
        center = view.pt(x, y)
        if thrusting > 0.05:
            flame_h = max(int(view.length(30) * thrusting), 3)
            flame = self.res.image("flame", (max(int(width * 0.5), 3), flame_h))
            rot = pygame.transform.rotate(flame, -bucket * 3.0)
            offset = height * 0.5 + flame_h * 0.45
            pos = (center[0] - math.sin(angle) * offset, center[1] + math.cos(angle) * offset)
            surface.blit(rot, rot.get_rect(center=(int(pos[0]), int(pos[1]))))
        if alpha < 255:
            tmp = sprite.copy()
            tmp.set_alpha(alpha)
            surface.blit(tmp, tmp.get_rect(center=center))
        else:
            surface.blit(sprite, sprite.get_rect(center=center))


def draw_panel(surface: pygame.Surface, rect: pygame.Rect, title: str | None = None) -> None:
    pygame.draw.rect(surface, COLORS["panel"], rect, border_radius=6)
    pygame.draw.rect(surface, COLORS["panel_border"], rect, 1, border_radius=6)
    if title:
        text(surface, title, (rect.x + 8, rect.y + 5), 20, COLORS["dim"])


def draw_line_chart(
    surface: pygame.Surface,
    rect: pygame.Rect,
    series: dict[str, tuple[tuple[int, int, int], Sequence[float]]],
    title: str,
) -> None:
    """Einfaches Liniendiagramm (z. B. Fitnessverlauf)."""
    draw_panel(surface, rect, title)
    inner = pygame.Rect(rect.x + 44, rect.y + 28, rect.w - 56, rect.h - 40)
    values = [v for _, vs in series.values() for v in vs]
    if len(values) < 2:
        return
    lo, hi = min(values), max(values)
    span = max(hi - lo, 1e-9)
    n = max(max(len(vs) for _, vs in series.values()) - 1, 1)
    pygame.draw.rect(surface, (30, 36, 58), inner)
    text(surface, f"{hi:.0f}", (rect.x + 4, inner.y - 2), 16, COLORS["dim"])
    text(surface, f"{lo:.0f}", (rect.x + 4, inner.bottom - 12), 16, COLORS["dim"])
    for i, (name, (color, vs)) in enumerate(series.items()):
        pts = [
            (inner.x + inner.w * k / n, inner.bottom - inner.h * (v - lo) / span)
            for k, v in enumerate(vs)
        ]
        if len(pts) >= 2:
            pygame.draw.lines(surface, color, False, pts, 2)
        text(surface, name, (rect.right - 220 + i * 70, rect.y + 6), 18, color)


def gene_color(value: float) -> tuple[int, int, int]:
    """Farbverlauf für normierte Genwerte (0 = dunkelblau, 1 = gelb)."""
    v = min(max(value, 0.0), 1.0)
    return (int(30 + 225 * v), int(60 + 150 * v), int(150 - 100 * v))


def draw_gene_row(
    surface: pygame.Surface,
    rect: pygame.Rect,
    normalized: FloatArray,
    marks: NDArray[np.bool_] | None = None,
) -> None:
    """Eine Zeile Gene als Farbstreifen; ``marks`` hebt Gene (z. B. Mutationen) hervor."""
    length = len(normalized)
    cell = rect.w / length
    for i, v in enumerate(normalized):
        r = pygame.Rect(int(rect.x + i * cell), rect.y, max(int(cell) + 1, 1), rect.h)
        pygame.draw.rect(surface, gene_color(float(v)), r)
        if marks is not None and marks[i]:
            pygame.draw.rect(surface, (255, 60, 60), r, 2)
