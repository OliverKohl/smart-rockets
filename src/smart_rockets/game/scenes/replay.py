"""Replay: der zuletzt gespeicherte Flug (Mensch und Computer) wird deterministisch nachgespielt."""

from __future__ import annotations

import json

from smart_rockets.game.app import App
from smart_rockets.game.scenes.menu import replay_path
from smart_rockets.game.scenes.play import PlayScene
from smart_rockets.sim.generator import generate_level
from smart_rockets.sim.level import load_level


def load_replay_scene(app: App) -> PlayScene | None:
    """Erzeugt die Replay-Szene oder ``None``, wenn noch kein Flug gespeichert wurde."""
    path = replay_path(app.root)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    level_id = str(data["level_id"])
    if level_id.startswith("gen-"):
        level = generate_level(int(level_id.split("-", 1)[1]))
    else:
        level = load_level(app.root / "levels" / "campaign" / f"{level_id}.toml")
    champion = None
    if data.get("kind") and data.get("version"):
        champion = app.registry.load(str(data["kind"]), str(data["key"]), str(data["version"]))
    return PlayScene(
        app, level_id, level, champion, str(data["tier"]), replay_actions=list(data["actions"])
    )
