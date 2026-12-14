"""Quality Gates: konfigurierbare Schwellwerte, die ein Champion bestehen muss."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GateResult:
    """Ergebnis eines einzelnen Gates."""

    name: str
    passed: bool
    value: float
    threshold: float
    detail: str = ""


def load_gates(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _min_gate(name: str, value: float, threshold: float, detail: str = "") -> GateResult:
    return GateResult(name, bool(value >= threshold), float(value), float(threshold), detail)


def evaluate_gates(kind: str, metrics: dict[str, float], gates: dict[str, Any]) -> list[GateResult]:
    """Prüft alle für die Lauf-Art definierten Gates anhand der Kennzahlen."""
    cfg = gates.get(kind, {})
    results: list[GateResult] = []
    if kind == "autopilot":
        results.append(
            _min_gate(
                "test_landing_rate",
                metrics["test_landing_rate"],
                float(cfg.get("min_test_landing_rate", 0.4)),
                "Share of landed flights on unseen test levels",
            )
        )
        results.append(
            _min_gate(
                "test_landing_rate_lower_bound",
                metrics["test_landing_rate_low"],
                float(cfg.get("min_test_landing_rate_lower_bound", 0.3)),
                "lower bound of the 95 % Wilson interval",
            )
        )
        results.append(
            _min_gate(
                "test_mean_score",
                metrics["test_mean_score"],
                float(cfg.get("min_test_mean_score", 400.0)),
                "mean game score on the test levels",
            )
        )
        results.append(
            _min_gate(
                "improvement_over_first_generation",
                metrics["validation_landing_rate"] - metrics["first_generation_landing_rate"],
                float(cfg.get("min_improvement", 0.1)),
                "Landequote (Validierung) minus beste Landequote der ersten Generation",
            )
        )
        if cfg.get("must_beat_random_search", True):
            results.append(
                _min_gate(
                    "beats_random_search",
                    metrics["test_landing_rate"] - metrics["random_search_test_landing_rate"],
                    float(cfg.get("random_search_margin", 0.0)),
                    "Landequote (Test) minus Landequote der besten Zufallssuche gleichen Budgets",
                )
            )
    else:
        results.append(
            GateResult(
                "lands_on_level",
                bool(metrics["landed"] >= 1.0),
                float(metrics["landed"]),
                1.0,
                "The flight plan must solve its training level",
            )
        )
        results.append(
            _min_gate(
                "min_score",
                metrics["score"],
                float(cfg.get("min_score", 1000.0)),
                "Spielwertung des Flugplans",
            )
        )
    if kind != "autopilot":
        # For the autopilot the curriculum changes the task, so the fitness curve is not comparable.
        results.append(
            _min_gate(
                "convergence",
                metrics.get("convergence_gain", 0.0),
                float(cfg.get("min_convergence_gain", 0.0)),
                "Beste Fitness im letzten Viertel minus erstes Viertel",
            )
        )
    previous = metrics.get("previous_landing_rate")
    if previous is not None and kind == "autopilot":
        tolerance = float(cfg.get("max_regression", 0.05))
        results.append(
            _min_gate(
                "no_regression",
                metrics["test_landing_rate"] - float(previous),
                -tolerance,
                "Landing rate (test) compared with the promoted champion",
            )
        )
    return results
