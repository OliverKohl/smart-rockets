"""Laden von Bildern und Tönen (mit Rückfall auf Stille, falls kein Audiogerät vorhanden ist)."""

from __future__ import annotations

from pathlib import Path

import pygame

from smart_rockets.game.assets import generate_assets


class _Silent:
    """Ersatz für ein Sound-Objekt, wenn kein Audio verfügbar ist."""

    def play(self, *args: object, **kwargs: object) -> None:
        return None

    def stop(self) -> None:
        return None

    def set_volume(self, volume: float) -> None:
        return None


class Resources:
    """Bündelt alle geladenen Assets. Fehlende Dateien werden automatisch neu erzeugt."""

    def __init__(self, root: Path) -> None:
        self.assets = root / "assets"
        if not (self.assets / "images" / "rocket_human.png").exists():
            generate_assets(self.assets)
        self.images: dict[str, pygame.Surface] = {}
        self._scaled: dict[tuple[str, int, int], pygame.Surface] = {}
        self.audio_ok = False
        self.muted = False
        self.sounds: dict[str, pygame.mixer.Sound | _Silent] = {}
        self._init_audio()
        for path in sorted((self.assets / "images").glob("*.png")):
            self.images[path.stem] = pygame.image.load(str(path)).convert_alpha()

    def _init_audio(self) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            self.audio_ok = True
        except pygame.error:
            self.audio_ok = False
        for path in sorted((self.assets / "audio").glob("*.wav")):
            if path.stem.startswith("music_"):
                continue
            try:
                self.sounds[path.stem] = (
                    pygame.mixer.Sound(str(path)) if self.audio_ok else _Silent()
                )
            except pygame.error:
                self.sounds[path.stem] = _Silent()

    def image(self, name: str, size: tuple[int, int] | None = None) -> pygame.Surface:
        base = self.images[name]
        if size is None:
            return base
        key = (name, size[0], size[1])
        if key not in self._scaled:
            self._scaled[key] = pygame.transform.smoothscale(base, size)
        return self._scaled[key]

    def play(self, name: str, volume: float = 0.6) -> None:
        if self.muted:
            return
        sound = self.sounds.get(name)
        if sound is not None:
            sound.set_volume(volume)
            sound.play()

    def music(self, name: str, volume: float = 0.35) -> None:
        if not self.audio_ok:
            return
        try:
            pygame.mixer.music.load(str(self.assets / "audio" / f"music_{name}.wav"))
            pygame.mixer.music.set_volume(0.0 if self.muted else volume)
            pygame.mixer.music.play(-1)
        except pygame.error:
            self.audio_ok = False

    def toggle_mute(self) -> None:
        self.muted = not self.muted
        if self.audio_ok:
            pygame.mixer.music.set_volume(0.0 if self.muted else 0.35)
