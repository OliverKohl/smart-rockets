"""Dateibasierter Run-Tracker: Manifest, Metriken (polars) und Artefakte je Lauf."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from smart_rockets.ga.engine import GenerationStats


def git_commit(root: Path) -> str:
    """Aktueller Commit-Hash oder ``unknown`` (ohne Git bzw. ohne Commit)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        text = out.stdout.strip()
        return text if out.returncode == 0 and text else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def genome_hash(genomes: list[NDArray[np.float64]] | NDArray[np.float64]) -> str:
    """Hash über alle Genome (Bytes), für den Determinismus-Test."""
    import hashlib

    h = hashlib.sha256()
    for g in genomes:
        h.update(np.ascontiguousarray(g, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


@dataclass
class RunTracker:
    """Schreibt alle Artefakte eines Laufs nach ``runs/<run_id>/``."""

    root: Path
    run_id: str

    @staticmethod
    def create(runs_dir: Path, name: str, seed: int, run_id: str | None = None) -> RunTracker:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        rid = run_id or f"{name}-s{seed}-{stamp}"
        directory = runs_dir / rid
        directory.mkdir(parents=True, exist_ok=True)
        return RunTracker(directory, rid)

    def write_manifest(self, project_root: Path, extra: dict[str, Any]) -> None:
        manifest: dict[str, Any] = {
            "run_id": self.run_id,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(project_root),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        }
        manifest.update(extra)
        (self.root / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    def write_json(self, name: str, data: Any) -> None:
        (self.root / name).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")

    def write_metrics(self, history: list[GenerationStats]) -> pl.DataFrame:
        frame = pl.DataFrame([h.to_row() for h in history])
        frame.write_csv(self.root / "metrics.csv")
        frame.write_parquet(self.root / "metrics.parquet")
        return frame

    def save_genomes(self, name: str, **arrays: NDArray[np.float64]) -> None:
        np.savez_compressed(self.root / name, **arrays)  # type: ignore[arg-type]
