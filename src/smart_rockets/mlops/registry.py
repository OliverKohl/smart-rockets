"""Modell-Registry: versionierte, freigegebene Champions (``models/<art>/<schlüssel>/vN``)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

TIERS = ("beginner", "intermediate", "expert")


@dataclass
class Champion:
    """Ein freigegebener Computergegner (Genom plus Metadaten).

    ``tiers`` enthält Genome früherer Generationen als Schwierigkeitsstufen: Anfänger und
    Fortgeschrittener sind frühe Entwicklungsstände, "expert" ist das Endergebnis.
    """

    kind: str
    key: str
    genome: list[float]
    schema: str
    gene_names: list[str]
    metrics: dict[str, Any] = field(default_factory=dict)
    tiers: dict[str, list[float]] = field(default_factory=dict)
    run_id: str = ""
    version: str = ""
    created: str = ""

    def genome_array(self, tier: str = "expert") -> NDArray[np.float64]:
        values = self.genome if tier == "expert" else self.tiers.get(tier, self.genome)
        return np.array(values, dtype=np.float64)

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=1)


class Registry:
    """Dateibasierte Registry. Das Spiel lädt ausschließlich Champions aus diesem Ordner."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _dir(self, kind: str, key: str) -> Path:
        return self.root / kind / key

    def versions(self, kind: str, key: str) -> list[str]:
        base = self._dir(kind, key)
        if not base.exists():
            return []
        found = [p.name for p in base.iterdir() if p.is_dir() and p.name.startswith("v")]
        return sorted(found, key=lambda v: int(v[1:]))

    def latest(self, kind: str, key: str) -> Champion | None:
        versions = self.versions(kind, key)
        if not versions:
            return None
        return self.load(kind, key, versions[-1])

    def load(self, kind: str, key: str, version: str) -> Champion:
        data = json.loads((self._dir(kind, key) / version / "champion.json").read_text("utf-8"))
        return Champion(**data)

    def save(self, champion: Champion, model_card: str = "") -> Path:
        versions = self.versions(champion.kind, champion.key)
        number = int(versions[-1][1:]) + 1 if versions else 1
        champion.version = f"v{number}"
        champion.created = datetime.now(UTC).isoformat(timespec="seconds")
        target = self._dir(champion.kind, champion.key) / champion.version
        target.mkdir(parents=True, exist_ok=True)
        (target / "champion.json").write_text(champion.to_json(), encoding="utf-8")
        if model_card:
            (target / "MODEL_CARD.md").write_text(model_card, encoding="utf-8")
        return target

    def find_for_level(self, level_stem: str) -> Champion | None:
        """Bester verfügbarer Gegner für ein Level: Autopilot (allgemein) vor Flugplan (levelgebunden)."""
        return self.latest("autopilot", "default") or self.latest("flightplan", level_stem)
