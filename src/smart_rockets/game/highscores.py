"""Lokale Bestenliste (JSON in ``saves/``)."""

from __future__ import annotations

import json
from pathlib import Path


class HighScores:
    """Beste Wertung des Menschen und des Computers je Level."""

    def __init__(self, root: Path) -> None:
        self.path = root / "saves" / "highscores.json"
        self.data: dict[str, dict[str, float]] = {}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.data = {}

    def best(self, level_id: str) -> float:
        return float(self.data.get(level_id, {}).get("human_score", 0.0))

    def submit(self, level_id: str, score: float, seconds: float) -> bool:
        """Trägt die Wertung ein. Gibt True zurück, wenn es ein neuer Rekord ist."""
        entry = self.data.setdefault(level_id, {})
        record = score > float(entry.get("human_score", 0.0))
        if record:
            entry["human_score"] = score
            entry["human_time"] = seconds
            self._save()
        return record

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
