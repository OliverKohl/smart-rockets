"""Vergleich: Zufallssuche vs. einfacher GA vs. der volle GA (mehrere Seeds, Bootstrap-CI)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from smart_rockets.ga.engine import GAConfig, GeneticAlgorithm
from smart_rockets.mlops.config import RunConfig, build_problem
from smart_rockets.mlops.evaluation import evaluate_autopilots, set_levels
from smart_rockets.mlops.stats import bootstrap_ci


def _simple_ga(cfg: GAConfig) -> GAConfig:
    return replace(
        cfg,
        islands=1,
        island_size=cfg.islands * cfg.island_size,
        crossover="one_point",
        mutation="gaussian",
        self_adaptive=False,
        migration_interval=0,
        stagnation_generations=10_000,
        novelty_weight=0.0,
        map_elites=False,
        memetic_top=0,
        memetic_steps=0,
    )


def run_benchmark(
    cfg: RunConfig, root: Path, seeds: int, levels: int = 30
) -> dict[str, dict[str, float]]:
    """Gleiches Evaluationsbudget für alle Verfahren; Maß: Landequote auf Validierungs-Levels."""
    if cfg.kind != "autopilot":
        raise ValueError("benchmark is only defined for autopilot runs")
    validation = set_levels("validation", levels)
    results: dict[str, list[float]] = {"random_search": [], "simple_ga": [], "full_ga": []}
    for k in range(seeds):
        seed = cfg.seed + k
        base = replace(cfg.ga, seed=seed)
        eval_cfg = replace(cfg.autopilot_eval, seed=seed)
        budget = base.islands * base.island_size * base.generations
        schema, _ = build_problem(replace(cfg, ga=base, autopilot_eval=eval_cfg), root)
        rng = np.random.Generator(np.random.PCG64([seed, 5]))
        pool = schema.random(rng, min(budget, 2000))
        ev = evaluate_autopilots(pool, validation)
        best = int(np.lexsort((-ev.mean_score, -ev.landing_rate))[0])
        results["random_search"].append(float(ev.landing_rate[best]))
        for name, ga_cfg in (("simple_ga", _simple_ga(base)), ("full_ga", base)):
            run_cfg = replace(cfg, ga=ga_cfg, autopilot_eval=eval_cfg)
            schema2, evaluator = build_problem(run_cfg, root)
            ga = GeneticAlgorithm(schema2, ga_cfg)
            ga.run(evaluator)
            top = np.stack(ga.best_genomes[-5:])
            tev = evaluate_autopilots(top, validation)
            results[name].append(float(tev.landing_rate.max()))
    summary = {}
    for name, values in results.items():
        median, low, high = bootstrap_ci(np.array(values))
        summary[name] = {"median": median, "ci_low": low, "ci_high": high, "n": float(len(values))}
    return summary
