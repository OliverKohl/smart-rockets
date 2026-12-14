"""Kommandozeile: ``python -m smart_rockets <befehl>`` (siehe ``run.sh`` / ``run.ps1``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from smart_rockets import __version__


def find_root() -> Path:
    """Projektwurzel: Ordner mit ``pyproject.toml`` und ``levels/`` (cwd, sonst Quellbaum)."""
    for start in (Path.cwd(), Path(__file__).resolve().parents[2]):
        for candidate in (start, *start.parents):
            if (candidate / "pyproject.toml").exists() and (candidate / "levels").exists():
                return candidate
    return Path.cwd()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smart-rockets", description="Smart Rockets")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("play", help="Start the game (menu)")

    def add_run_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default="configs/train_autopilot.toml")
        p.add_argument(
            "--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE"
        )

    p = sub.add_parser("train", help="Headless training with run tracking")
    add_run_args(p)
    p.add_argument("--run-id")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="stop cleanly after this time (writes a checkpoint)",
    )

    p = sub.add_parser("train-view", help="Watch training live (with speed-up)")
    add_run_args(p)

    p = sub.add_parser("pipeline", help="Train, evaluate, check gates, report, promote")
    add_run_args(p)
    p.add_argument("--gates", default="configs/gates.toml")
    p.add_argument("--promote", action="store_true")
    p.add_argument("--run-id")
    p.add_argument("--resume", action="store_true", help="resume/finish the run given by --run-id")
    p.add_argument("--skip-determinism", action="store_true")

    p = sub.add_parser("determinism", help="Determinism check (two mini runs)")
    add_run_args(p)

    p = sub.add_parser("evaluate", help="Evaluate the promoted champion on the test set")
    p.add_argument("--kind", default="autopilot")
    p.add_argument("--key", default="default")
    p.add_argument("--levels", type=int, default=100)

    p = sub.add_parser("benchmark", help="Random search vs simple GA vs full GA")
    add_run_args(p)
    p.add_argument("--seeds", type=int, default=3)

    p = sub.add_parser("level-gen", help="Write a procedural level as TOML")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out")

    sub.add_parser("guard", help="Check that no ML frameworks are used")
    sub.add_parser("assets", help="Regenerate images and audio files")
    sub.add_parser("campaign", help="Validate and list campaign levels")
    return parser


def _progress(stats, engine) -> None:  # type: ignore[no-untyped-def]
    extra = " ".join(
        f"{k}={v:g}" for k, v in stats.extras.items() if k in ("difficulty", "horizon_ticks")
    )
    print(
        f"gen {stats.generation:4d}  best {stats.best:8.1f}  mean {stats.mean:8.1f}  "
        f"landed(best) {stats.success_best:4.2f}  landed(mean) {stats.success_mean:4.2f}  "
        f"diversity {stats.diversity:5.3f}  {extra}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = find_root()
    cmd = args.command

    if cmd == "play":
        from smart_rockets.game.app import run_game

        return run_game(root)

    if cmd == "train-view":
        from smart_rockets.game.app import run_training_view

        return run_training_view(root, root / args.config, args.overrides)

    if cmd == "guard":
        from smart_rockets.mlops.guard import forbidden_dependencies, forbidden_imports

        bad = forbidden_dependencies(root / "pyproject.toml") + forbidden_imports(root / "src")
        print("OK: no forbidden ML dependencies" if not bad else f"FORBIDDEN: {bad}")
        return 1 if bad else 0

    if cmd == "assets":
        from smart_rockets.game.assets import generate_assets

        generate_assets(root / "assets")
        print("assets written to", root / "assets")
        return 0

    if cmd == "level-gen":
        from smart_rockets.sim.generator import generate_level
        from smart_rockets.sim.level import level_to_toml

        text = level_to_toml(generate_level(args.seed))
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0

    if cmd == "campaign":
        from smart_rockets.planning.analysis import analyze_level
        from smart_rockets.sim.level import load_level

        failed = 0
        for path in sorted((root / "levels" / "campaign").glob("*.toml")):
            level = load_level(path)
            analysis = analyze_level(level)
            ok = analysis.solvable
            failed += 0 if ok else 1
            print(
                f"{path.name:32s} route {analysis.route_length:7.0f} px  {'OK' if ok else 'UNSOLVABLE'}"
            )
        return 1 if failed else 0

    from smart_rockets.mlops.config import load_run_config
    from smart_rockets.mlops.gates import load_gates
    from smart_rockets.mlops.pipeline import determinism_check, run_pipeline, train
    from smart_rockets.mlops.registry import Registry
    from smart_rockets.mlops.tracker import RunTracker

    registry = Registry(root / "models")
    runs_dir = root / "runs"

    if cmd == "evaluate":
        import numpy as np

        from smart_rockets.mlops.evaluation import evaluate_autopilots, set_levels
        from smart_rockets.mlops.stats import wilson_interval

        champion = registry.latest(args.kind, args.key)
        if champion is None:
            print("no promoted champion available")
            return 1
        levels = set_levels("test", args.levels)
        ev = evaluate_autopilots(champion.genome_array()[None, :], levels)
        rate, low, high = wilson_interval(int(ev.landed.sum()), len(levels))
        print(
            json.dumps(
                {
                    "version": champion.version,
                    "landing_rate": rate,
                    "ci95": [low, high],
                    "mean_score": float(np.mean(ev.score)),
                },
                indent=1,
            )
        )
        return 0

    cfg = load_run_config(root / args.config, args.overrides)

    if cmd == "determinism":
        ok, a, b = determinism_check(cfg, root)
        print(f"deterministic={ok} hashes={a} {b}")
        return 0 if ok else 1

    if cmd == "benchmark":
        from smart_rockets.mlops.benchmark import run_benchmark

        summary = run_benchmark(cfg, root, args.seeds)
        print(json.dumps(summary, indent=1))
        return 0

    if cmd == "train":
        tracker = RunTracker.create(runs_dir, cfg.name, cfg.seed, args.run_id)
        tracker.write_json("config.json", cfg.raw)
        tracker.write_manifest(root, {"kind": cfg.kind, "seed": cfg.seed})
        outcome = train(
            cfg, root, tracker, _progress, resume=args.resume, max_seconds=args.max_seconds
        )
        state = "finished" if outcome.finished else "paused (continue with --resume)"
        print(f"{state} after {outcome.seconds:.0f}s, run: {tracker.root}")
        return 0

    if cmd == "pipeline":
        gates = load_gates(root / args.gates)
        result = run_pipeline(
            cfg,
            root,
            gates,
            runs_dir,
            registry,
            promote=args.promote,
            run_id=args.run_id,
            on_generation=_progress,
            skip_determinism=args.skip_determinism,
            resume=args.resume,
        )
        print("\nGates:")
        for g in result.gates:
            print(
                f"  {'PASS' if g.passed else 'FAIL'}  {g.name:36s} {g.value:8.3f} (threshold {g.threshold:.3f})"
            )
        print(f"\nReport: {result.run_dir / 'report.html'}")
        print("promoted" if result.promoted else "not promoted")
        return 0 if result.passed else 2

    return 1


if __name__ == "__main__":
    sys.exit(main())
