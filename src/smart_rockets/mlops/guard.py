"""Abhängigkeits-Wächter: stellt sicher, dass kein Machine-Learning-Framework verwendet wird."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

FORBIDDEN = frozenset(
    {
        "torch",
        "tensorflow",
        "keras",
        "sklearn",
        "scikit-learn",
        "jax",
        "jaxlib",
        "xgboost",
        "lightgbm",
        "catboost",
        "neat",
        "neat-python",
        "stable-baselines3",
        "gymnasium",
        "gym",
        "onnx",
        "onnxruntime",
        "transformers",
        "deap",
        "pygad",
    }
)


def _canonical(name: str) -> str:
    return re.split(r"[<>=!~\[; ]", name.strip(), maxsplit=1)[0].lower().replace("_", "-")


def forbidden_dependencies(pyproject: Path) -> list[str]:
    """Verbotene Pakete in den Abhängigkeiten (Laufzeit und Dev)."""
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    deps = list(data.get("project", {}).get("dependencies", []))
    for group in data.get("dependency-groups", {}).values():
        deps += [d for d in group if isinstance(d, str)]
    return sorted({_canonical(d) for d in deps} & {_canonical(f) for f in FORBIDDEN})


def forbidden_imports(source_dir: Path) -> list[str]:
    """Verbotene Importe im Quellcode (``datei: modul``)."""
    names = {_canonical(f).replace("-", "_") for f in FORBIDDEN} | {"sklearn"}
    found: list[str] = []
    for path in sorted(source_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            for module in modules:
                if module.split(".")[0].lower() in names:
                    found.append(f"{path}: {module}")
    return found
