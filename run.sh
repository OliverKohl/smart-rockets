#!/usr/bin/env bash
# Wrapper for macOS / Linux. All logic lives in the Python CLI (smart-rockets).
# Usage: ./run.sh <command> [args...]      (./run.sh help for the list)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. Install it from https://docs.astral.sh/uv/ and run again." >&2
  exit 1
fi

cmd="${1:-help}"
[ "$#" -gt 0 ] && shift


case "$cmd" in
  setup)        uv sync ;;
  play)         uv run smart-rockets play "$@" ;;
  train-view)   uv run smart-rockets train-view "$@" ;;
  train)        uv run smart-rockets train "$@" ;;
  pipeline)     uv run smart-rockets pipeline "$@" ;;
  promote)      uv run smart-rockets pipeline --promote "$@" ;;
  evaluate)     uv run smart-rockets evaluate "$@" ;;
  benchmark)    uv run smart-rockets benchmark "$@" ;;
  determinism)  uv run smart-rockets determinism "$@" ;;
  level-gen)    uv run smart-rockets level-gen "$@" ;;
  campaign)     uv run smart-rockets campaign "$@" ;;
  assets)       uv run smart-rockets assets "$@" ;;
  guard)        uv run smart-rockets guard "$@" ;;
  test)         uv run pytest "$@" ;;
  lint)         uv run ruff check . && uv run ruff format --check . && uv run mypy src ;;
  format)       uv run ruff format . && uv run ruff check --fix . ;;
  ci)
    uv run ruff check .
    uv run ruff format --check .
    uv run mypy src
    uv run smart-rockets guard
    uv run pytest
    uv run smart-rockets campaign
    uv run smart-rockets pipeline --config configs/smoke.toml --gates configs/gates_smoke.toml \
      --run-id ci-smoke
    ;;
  help|-h|--help)
    cat <<'HELP'
Commands:
  setup        install dependencies (uv sync)
  play         start the game (menu)
  train-view   watch training live (with speed-up)
  train        headless training          (--config, --set, --run-id, --resume, --max-seconds)
  pipeline     train + evaluate + gates + report  (--promote publishes the champion)
  promote      pipeline with --promote
  evaluate     evaluate the promoted champion on the test set
  benchmark    random search vs simple GA vs full GA
  determinism  determinism check
  level-gen    write a procedural level as TOML  (--seed N)
  campaign     validate the campaign levels
  assets       regenerate images and audio
  guard        check that no ML frameworks are used
  test         pytest
  lint         ruff + mypy
  format       ruff format
  ci           everything the CI pipeline runs
HELP
    ;;
  *) echo "Unknown command: $cmd (try: ./run.sh help)" >&2; exit 2 ;;
esac
