"""Registry, gates, guard, config, pipeline and CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from smart_rockets.mlops.config import apply_overrides, load_run_config
from smart_rockets.mlops.gates import evaluate_gates, load_gates
from smart_rockets.mlops.guard import forbidden_dependencies, forbidden_imports
from smart_rockets.mlops.registry import Champion, Registry


def make_champion(version: str = "") -> Champion:
    return Champion(
        kind="autopilot",
        key="default",
        genome=[1.0, 2.0],
        schema="abc",
        gene_names=["a", "b"],
        tiers={"beginner": [0.0, 0.0]},
    )


def test_registry_versions_and_tiers(tmp_path) -> None:
    reg = Registry(tmp_path)
    assert reg.latest("autopilot", "default") is None
    reg.save(make_champion(), "card")
    reg.save(make_champion(), "card")
    latest = reg.latest("autopilot", "default")
    assert latest is not None and latest.version == "v2"
    assert latest.genome_array("expert").tolist() == [1.0, 2.0]
    assert latest.genome_array("beginner").tolist() == [0.0, 0.0]
    assert (tmp_path / "autopilot" / "default" / "v2" / "MODEL_CARD.md").exists()


def test_gates_pass_and_fail(root) -> None:
    gates = load_gates(root / "configs/gates.toml")
    good = {
        "test_landing_rate": 0.9,
        "test_landing_rate_low": 0.8,
        "test_mean_score": 2000.0,
        "validation_landing_rate": 0.9,
        "first_generation_landing_rate": 0.1,
        "random_search_test_landing_rate": 0.2,
    }
    results = evaluate_gates("autopilot", good, gates)
    assert results and all(g.passed for g in results)
    bad = dict(good, test_landing_rate=0.0, test_landing_rate_low=0.0, test_mean_score=0.0)
    assert not all(g.passed for g in evaluate_gates("autopilot", bad, gates))


def test_config_overrides(root) -> None:
    cfg = load_run_config(root / "configs/smoke.toml", ["ga.generations=3", "run.seed=9"])
    assert cfg.ga.generations == 3 and cfg.seed == 9
    data = apply_overrides({"ga": {"x": 1}}, ["ga.x=2", "new.key=true"])
    assert data["ga"]["x"] == 2 and data["new"]["key"] is True


def test_guard_accepts_project_and_rejects_ml(root, tmp_path) -> None:
    assert forbidden_dependencies(root / "pyproject.toml") == []
    assert forbidden_imports(root / "src") == []
    bad = tmp_path / "pyproject.toml"
    bad.write_text('[project]\nname="x"\ndependencies=["torch>=2", "numpy"]\n', encoding="utf-8")
    assert forbidden_dependencies(bad) == ["torch"]
    src = tmp_path / "src"
    src.mkdir()
    (src / "m.py").write_text("import sklearn.cluster\n", encoding="utf-8")
    assert forbidden_imports(src)


def run_cli(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    import os

    env = dict(
        os.environ, PYTHONPATH=str(root / "src"), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy"
    )
    return subprocess.run(
        [sys.executable, "-m", "smart_rockets", *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=170,
    )


def test_cli_guard_and_campaign(root) -> None:
    assert run_cli(root, "guard").returncode == 0
    assert run_cli(root, "campaign").returncode == 0


@pytest.mark.slow
def test_determinism_command(root) -> None:
    out = run_cli(root, "determinism", "--config", "configs/smoke.toml")
    assert out.returncode == 0, out.stdout + out.stderr
