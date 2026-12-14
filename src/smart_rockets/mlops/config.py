"""Laden und Überschreiben von Lauf-Konfigurationen (``configs/*.toml``)."""

from __future__ import annotations

import copy
import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from smart_rockets.agents.autopilot import autopilot_schema
from smart_rockets.agents.autopilot_eval import AutopilotEvalConfig, AutopilotEvaluator
from smart_rockets.agents.flightplan import (
    FlightPlanEvalConfig,
    FlightPlanEvaluator,
    flightplan_schema,
)
from smart_rockets.ga.engine import GAConfig
from smart_rockets.ga.evaluation import Evaluator
from smart_rockets.ga.schema import GenomeSchema
from smart_rockets.sim.level import Level, load_level


def _typed(cls: type, data: dict[str, Any]) -> Any:
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


@dataclass(frozen=True)
class RunConfig:
    """Vollständige Konfiguration eines Trainingslaufs."""

    kind: str
    name: str
    seed: int
    workers: int
    level_file: str | None
    segments: int
    ga: GAConfig
    autopilot_eval: AutopilotEvalConfig
    flightplan_eval: FlightPlanEvalConfig
    validation_levels: int
    test_levels: int
    random_budget: int
    snapshot_fractions: tuple[float, float]
    raw: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def level_key(self) -> str:
        """Schlüssel in der Modell-Registry: Level-Name (Flugplan) oder ``default`` (Autopilot)."""
        if self.kind == "flightplan" and self.level_file:
            return Path(self.level_file).stem
        return "default"


def resolve_workers(requested: int) -> int:
    """0 bedeutet automatisch: alle Kerne außer einem, höchstens 8."""
    if requested > 0:
        return requested
    return max(1, min((os.cpu_count() or 2) - 1, 8))


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Wendet ``abschnitt.schlüssel=wert``-Überschreibungen an (Wert wird als TOML geparst)."""
    result = copy.deepcopy(data)
    for item in overrides:
        key, _, raw = item.partition("=")
        section, _, name = key.strip().partition(".")
        parsed = tomllib.loads(f"v = {raw.strip()}")["v"]
        result.setdefault(section, {})[name] = parsed
    return result


def config_from_dict(data: dict[str, Any]) -> RunConfig:
    run = data.get("run", {})
    seed = int(run.get("seed", 0))
    ga_data = {"seed": seed, **data.get("ga", {})}
    eval_data = {"seed": seed, **data.get("eval", {})}
    workers = resolve_workers(int(run.get("workers", 0)))
    eval_data.setdefault("workers", workers)
    post = data.get("post", {})
    fractions = post.get("snapshot_fractions", [0.15, 0.4])
    return RunConfig(
        kind=str(run.get("kind", "autopilot")),
        name=str(run.get("name", "run")),
        seed=seed,
        workers=workers,
        level_file=data.get("level", {}).get("file"),
        segments=int(data.get("flightplan", {}).get("segments", 100)),
        ga=GAConfig.from_dict(ga_data),
        autopilot_eval=_typed(AutopilotEvalConfig, eval_data),
        flightplan_eval=_typed(FlightPlanEvalConfig, data.get("flightplan", {})),
        validation_levels=int(post.get("validation_levels", 40)),
        test_levels=int(post.get("test_levels", 100)),
        random_budget=int(post.get("random_budget", 2000)),
        snapshot_fractions=(float(fractions[0]), float(fractions[1])),
        raw=data,
    )


def load_run_config(path: str | Path, overrides: list[str] | None = None) -> RunConfig:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return config_from_dict(apply_overrides(data, overrides or []))


def load_config_level(cfg: RunConfig, root: Path) -> Level:
    if cfg.level_file is None:
        raise ValueError("flightplan runs need a [level] file")
    return load_level(root / cfg.level_file)


def build_problem(cfg: RunConfig, root: Path) -> tuple[GenomeSchema, Evaluator]:
    """Erzeugt Schema und Evaluator passend zur Lauf-Art."""
    if cfg.kind == "autopilot":
        return autopilot_schema(), AutopilotEvaluator(cfg.autopilot_eval)
    if cfg.kind == "flightplan":
        level = load_config_level(cfg, root)
        return flightplan_schema(cfg.segments), FlightPlanEvaluator(level, cfg.flightplan_eval)
    raise ValueError(f"unknown run kind: {cfg.kind}")
