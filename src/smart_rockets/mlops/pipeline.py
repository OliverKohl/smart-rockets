"""Training, Evaluation, Quality Gates, Bericht und Freigabe als eine verifizierbare Pipeline."""

from __future__ import annotations

import html
import json
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from smart_rockets.ga.engine import GenerationStats, GeneticAlgorithm
from smart_rockets.ga.schema import GenomeSchema
from smart_rockets.mlops.config import RunConfig, build_problem, load_config_level
from smart_rockets.mlops.evaluation import (
    LevelEvaluation,
    evaluate_autopilots,
    evaluate_flightplans,
    set_levels,
)
from smart_rockets.mlops.gates import GateResult, evaluate_gates
from smart_rockets.mlops.registry import Champion, Registry
from smart_rockets.mlops.stats import wilson_interval
from smart_rockets.mlops.tracker import RunTracker, genome_hash

FloatArray = NDArray[np.float64]
Callback = Callable[[GenerationStats, GeneticAlgorithm], None]


class TimeBudgetExceeded(Exception):
    """Wird nach dem Speichern eines Checkpoints ausgelöst, wenn das Zeitbudget erschöpft ist."""


@dataclass
class TrainOutcome:
    """Ergebnis des Trainings."""

    ga: GeneticAlgorithm
    schema: GenomeSchema
    seconds: float
    finished: bool = True


@dataclass
class PipelineOutcome:
    """Gesamtergebnis der Pipeline."""

    run_id: str
    run_dir: Path
    metrics: dict[str, float]
    gates: list[GateResult]
    champion: Champion
    promoted: bool = False
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(g.passed for g in self.gates)


# ------------------------------------------------------------------------ Training


def train(
    cfg: RunConfig,
    root: Path,
    tracker: RunTracker | None = None,
    on_generation: Callback | None = None,
    checkpoint_every: int = 10,
    resume: bool = False,
    max_seconds: float | None = None,
) -> TrainOutcome:
    """Trainiert headless. Mit ``resume`` wird ein vorhandener Checkpoint fortgesetzt."""
    schema, evaluator = build_problem(cfg, root)
    ga = GeneticAlgorithm(schema, cfg.ga)
    checkpoint_dir = tracker.root / "checkpoint" if tracker else None
    if resume and checkpoint_dir is not None and (checkpoint_dir / "meta.json").exists():
        ga.load_checkpoint(checkpoint_dir)
    start = time.time()

    def callback(stats: GenerationStats, engine: GeneticAlgorithm) -> None:
        if tracker is not None:
            tracker.write_metrics(engine.history)
            if checkpoint_dir is not None and (stats.generation + 1) % checkpoint_every == 0:
                engine.save_checkpoint(checkpoint_dir)
        if on_generation is not None:
            on_generation(stats, engine)
        if max_seconds is not None and time.time() - start > max_seconds:
            raise TimeBudgetExceeded

    remaining = cfg.ga.generations - ga.generation
    finished = True
    if remaining > 0:
        try:
            ga.run(evaluator, callback, generations=remaining)
        except TimeBudgetExceeded:
            finished = False
    if checkpoint_dir is not None:
        ga.save_checkpoint(checkpoint_dir)
    close = getattr(evaluator, "close", None)
    if callable(close):
        close()
    return TrainOutcome(ga, schema, time.time() - start, finished)


def determinism_check(cfg: RunConfig, root: Path) -> tuple[bool, str, str]:
    """Zwei identische Mini-Läufe müssen bitgleiche Genome liefern."""
    ga_small = replace(
        cfg.ga,
        islands=2,
        island_size=10,
        generations=3,
        migration_interval=2,
        memetic_top=0,
        memetic_steps=0,
    )
    small = replace(
        cfg,
        ga=ga_small,
        autopilot_eval=replace(cfg.autopilot_eval, workers=0, levels_per_generation=2),
    )
    hashes = []
    for _ in range(2):
        outcome = train(small, root)
        hashes.append(genome_hash(outcome.ga.best_genomes + [outcome.ga.genomes()]))
    return hashes[0] == hashes[1], hashes[0], hashes[1]


# ---------------------------------------------------------------------- Evaluation


def _level_job(genomes: FloatArray, seed_level: Any) -> LevelEvaluation:
    return evaluate_autopilots(genomes, [seed_level])


def evaluate_on_levels(genomes: FloatArray, levels: list[Any], workers: int) -> LevelEvaluation:
    """Wie ``evaluate_autopilots``, optional parallel über Levels."""
    if workers <= 1 or len(levels) < 4:
        return evaluate_autopilots(genomes, levels)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_level_job, [genomes] * len(levels), levels))
    return LevelEvaluation(
        landed=np.concatenate([p.landed for p in parts], axis=1),
        score=np.concatenate([p.score for p in parts], axis=1),
        time=np.concatenate([p.time for p in parts], axis=1),
    )


def select_champion(
    outcome: TrainOutcome, cfg: RunConfig, root: Path
) -> tuple[FloatArray, dict[int, int]]:
    """Wählt aus den besten Genomen der letzten Generationen den besten auf der Validierung."""
    ga = outcome.ga
    candidates = np.stack(ga.best_genomes[-10:])
    if cfg.kind == "autopilot":
        levels = set_levels("validation", cfg.validation_levels)
        ev = evaluate_on_levels(candidates, levels, cfg.workers)
    else:
        ev = evaluate_flightplans(candidates, load_config_level(cfg, root))
    order = np.lexsort((-ev.mean_score, -ev.landing_rate))
    return candidates[order[0]], {}


def _convergence_gain(history: list[GenerationStats]) -> float:
    best = np.array([h.best for h in history])
    quarter = max(len(best) // 4, 1)
    return float(best[-quarter:].mean() - best[:quarter].mean())


def evaluate_champion(
    outcome: TrainOutcome, cfg: RunConfig, root: Path, champion_genome: FloatArray
) -> dict[str, float]:
    """Berechnet alle Kennzahlen, die die Gates benötigen."""
    ga = outcome.ga
    metrics: dict[str, float] = {
        "generations": float(len(ga.history)),
        "train_seconds": outcome.seconds,
        "best_fitness_final": float(ga.history[-1].best),
        "convergence_gain": _convergence_gain(ga.history),
    }
    if cfg.kind == "flightplan":
        level = load_config_level(cfg, root)
        ev = evaluate_flightplans(champion_genome[None, :], level)
        metrics["landed"] = float(ev.landed[0, 0])
        metrics["score"] = float(ev.score[0, 0])
        metrics["time"] = float(ev.time[0, 0])
        return metrics

    validation = set_levels("validation", cfg.validation_levels)
    test = set_levels("test", cfg.test_levels)
    first = ga.best_genomes[0]
    rng = np.random.Generator(np.random.PCG64([cfg.seed, 99]))
    random_pop = outcome.schema.random(rng, cfg.random_budget)

    val_ev = evaluate_on_levels(np.stack([champion_genome, first]), validation, cfg.workers)
    metrics["validation_landing_rate"] = float(val_ev.landing_rate[0])
    metrics["first_generation_landing_rate"] = float(val_ev.landing_rate[1])

    rand_val = evaluate_on_levels(random_pop, validation, cfg.workers)
    best_random = random_pop[int(np.lexsort((-rand_val.mean_score, -rand_val.landing_rate))[0])]

    test_ev = evaluate_on_levels(np.stack([champion_genome, best_random]), test, cfg.workers)
    landed = int(test_ev.landed[0].sum())
    rate, low, high = wilson_interval(landed, len(test))
    metrics.update(
        {
            "test_levels": float(len(test)),
            "test_landing_rate": rate,
            "test_landing_rate_low": low,
            "test_landing_rate_high": high,
            "test_mean_score": float(test_ev.mean_score[0]),
            "test_mean_time": float(test_ev.time[0][test_ev.landed[0]].mean())
            if test_ev.landed[0].any()
            else float("nan"),
            "random_search_test_landing_rate": float(test_ev.landing_rate[1]),
            "random_search_budget": float(cfg.random_budget),
        }
    )
    return metrics


# ----------------------------------------------------------------------- Berichte


def _svg_chart(history: list[GenerationStats]) -> str:
    width, height, pad = 720, 260, 36
    series = {
        "best": ("#e0a100", [h.best for h in history]),
        "mean": ("#3b82f6", [h.mean for h in history]),
        "median": ("#10b981", [h.median for h in history]),
    }
    values = [v for _, (_, vs) in series.items() for v in vs]
    lo, hi = min(values), max(values)
    span = max(hi - lo, 1e-9)
    n = max(len(history) - 1, 1)

    def point(i: int, v: float) -> str:
        x = pad + (width - 2 * pad) * i / n
        y = height - pad - (height - 2 * pad) * (v - lo) / span
        return f"{x:.1f},{y:.1f}"

    lines = []
    for name, (color, vs) in series.items():
        pts = " ".join(point(i, v) for i, v in enumerate(vs))
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}">'
            f"<title>{name}</title></polyline>"
        )
    legend = "".join(
        f'<text x="{pad + 90 * i}" y="14" fill="{c}" font-size="12">{n}</text>'
        for i, (n, (c, _)) in enumerate(series.items())
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="background:#fafafa;border:1px solid #ddd">{legend}{"".join(lines)}'
        f'<text x="{pad}" y="{height - 8}" font-size="11">Generation 0 - {len(history) - 1}</text>'
        f'<text x="2" y="{pad}" font-size="11">{hi:.0f}</text>'
        f'<text x="2" y="{height - pad}" font-size="11">{lo:.0f}</text></svg>'
    )


def write_report(
    tracker: RunTracker,
    cfg: RunConfig,
    outcome: TrainOutcome,
    champion: Champion,
    metrics: dict[str, float],
    gates: list[GateResult],
) -> None:
    """Schreibt ``report.html`` und ``summary.json`` in den Lauf-Ordner."""
    rows = "".join(
        f"<tr><td>{html.escape(g.name)}</td><td>{'PASS' if g.passed else 'FAIL'}</td>"
        f"<td>{g.value:.3f}</td><td>{g.threshold:.3f}</td><td>{html.escape(g.detail)}</td></tr>"
        for g in gates
    )
    genes = "".join(
        f"<tr><td>{html.escape(n)}</td><td>{v:.4f}</td></tr>"
        for n, v in zip(champion.gene_names, champion.genome, strict=True)
    )
    metric_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v:.4f}</td></tr>" for k, v in sorted(metrics.items())
    )
    verdict = "PASS" if all(g.passed for g in gates) else "FAIL"
    gene_table = (
        genes
        if len(champion.genome) <= 60
        else f"<tr><td>{len(champion.genome)} genes (see champion.json)</td></tr>"
    )
    head = '<table border="1" cellpadding="4">'
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>{html.escape(tracker.run_id)}</title>
<body style="font-family:sans-serif;max-width:900px;margin:2em auto">
<h1>Run {html.escape(tracker.run_id)} - {verdict}</h1>
<p>Kind: {cfg.kind}, seed {cfg.seed}, generations {len(outcome.ga.history)},
duration {outcome.seconds:.0f} s</p>
<h2>Fitness history</h2>{_svg_chart(outcome.ga.history)}
<h2>Quality gates</h2>{head}<tr><th>Gate</th><th>Status</th><th>Value</th><th>Threshold</th>
<th>Description</th></tr>{rows}</table>
<h2>Metrics</h2>{head}{metric_rows}</table>
<h2>Champion genes</h2>{head}{gene_table}</table>
</body></html>"""
    (tracker.root / "report.html").write_text(page, encoding="utf-8")
    tracker.write_json(
        "summary.json",
        {
            "run_id": tracker.run_id,
            "passed": all(g.passed for g in gates),
            "metrics": metrics,
            "gates": [g.__dict__ for g in gates],
        },
    )


def model_card(
    cfg: RunConfig, metrics: dict[str, float], gates: list[GateResult], run_id: str
) -> str:
    """Erzeugt die Model Card (Markdown) zum freigegebenen Champion."""
    lines = [
        f"# Model Card: {cfg.kind} / {cfg.level_key}",
        "",
        f"- Run: `{run_id}`, seed {cfg.seed}",
        "- Method: genetic algorithm (island model, SBX, polynomial mutation); "
        "no machine learning, no neural network",
        f"- Generations: {cfg.ga.generations}, islands {cfg.ga.islands} x {cfg.ga.island_size}",
        "",
        "## Metrics",
        *[f"- {k}: {v:.4f}" for k, v in sorted(metrics.items())],
        "",
        "## Gates",
        *[
            f"- {'PASS' if g.passed else 'FAIL'} {g.name}: {g.value:.3f} "
            f"(threshold {g.threshold:.3f})"
            for g in gates
        ],
        "",
        "## Limits",
        "- Autopilot: tested on procedurally generated levels (seed sets validation/test); "
        "obstacles are rectangular and the physics are fixed.",
        "- Flight plan: valid only for its training level and not robust against changes.",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- Pipeline


def run_pipeline(
    cfg: RunConfig,
    root: Path,
    gates_config: dict[str, Any],
    runs_dir: Path,
    registry: Registry,
    promote: bool = False,
    run_id: str | None = None,
    on_generation: Callback | None = None,
    skip_determinism: bool = False,
    resume: bool = False,
) -> PipelineOutcome:
    """Vollständiger Ablauf: Determinismus, Training, Evaluation, Gates, Bericht, Freigabe."""
    tracker = RunTracker.create(runs_dir, cfg.name, cfg.seed, run_id)
    tracker.write_json("config.json", cfg.raw)
    deterministic = True
    if not skip_determinism:
        deterministic, h1, h2 = determinism_check(cfg, root)
        tracker.write_json("determinism.json", {"ok": deterministic, "hash_a": h1, "hash_b": h2})

    outcome = train(cfg, root, tracker, on_generation, resume=resume)
    genome, _ = select_champion(outcome, cfg, root)
    metrics = evaluate_champion(outcome, cfg, root, genome)
    metrics["deterministic"] = 1.0 if deterministic else 0.0

    previous = registry.latest(cfg.kind, cfg.level_key)
    if previous is not None and "test_landing_rate" in previous.metrics:
        metrics["previous_landing_rate"] = float(previous.metrics["test_landing_rate"])
    gates = evaluate_gates(cfg.kind, metrics, gates_config)
    gates.append(
        GateResult(
            "deterministic",
            deterministic,
            float(deterministic),
            1.0,
            "same seed, same result",
        )
    )

    best = outcome.ga.best_genomes
    count = len(best)
    tiers = {
        "beginner": best[int(cfg.snapshot_fractions[0] * (count - 1))].tolist(),
        "intermediate": best[int(cfg.snapshot_fractions[1] * (count - 1))].tolist(),
    }
    champion = Champion(
        kind=cfg.kind,
        key=cfg.level_key,
        genome=genome.tolist(),
        schema=outcome.schema.fingerprint(),
        gene_names=outcome.schema.names,
        metrics=metrics,
        tiers=tiers,
        run_id=tracker.run_id,
    )
    tracker.write_manifest(
        root,
        {
            "kind": cfg.kind,
            "seed": cfg.seed,
            "schema": outcome.schema.fingerprint(),
            "genome_hash": genome_hash([genome]),
            "level_sets": {"validation": cfg.validation_levels, "test": cfg.test_levels},
        },
    )
    tracker.save_genomes("best_by_generation.npz", genomes=np.stack(best))
    tracker.write_json("champion.json", json.loads(champion.to_json()))
    write_report(tracker, cfg, outcome, champion, metrics, gates)

    result = PipelineOutcome(tracker.run_id, tracker.root, metrics, gates, champion)
    if promote and result.passed:
        registry.save(champion, model_card(cfg, metrics, gates, tracker.run_id))
        result.promoted = True
    return result
