# Wrapper for Windows (PowerShell). All logic lives in the Python CLI (smart-rockets).
# Usage: .\run.ps1 <command> [args...]      (.\run.ps1 help for the list)
param(
    [Parameter(Position = 0)][string]$Command = "help",
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv is not installed. Install it from https://docs.astral.sh/uv/ and run again."
    exit 1
}

function Invoke-Step {
    param([string[]]$StepArgs)
    & uv @StepArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

switch ($Command) {
    "setup"       { Invoke-Step @("sync") }
    "play"        { Invoke-Step (@("run", "smart-rockets", "play") + $Rest) }
    "train-view"  { Invoke-Step (@("run", "smart-rockets", "train-view") + $Rest) }
    "train"       { Invoke-Step (@("run", "smart-rockets", "train") + $Rest) }
    "pipeline"    { Invoke-Step (@("run", "smart-rockets", "pipeline") + $Rest) }
    "promote"     { Invoke-Step (@("run", "smart-rockets", "pipeline", "--promote") + $Rest) }
    "evaluate"    { Invoke-Step (@("run", "smart-rockets", "evaluate") + $Rest) }
    "benchmark"   { Invoke-Step (@("run", "smart-rockets", "benchmark") + $Rest) }
    "determinism" { Invoke-Step (@("run", "smart-rockets", "determinism") + $Rest) }
    "level-gen"   { Invoke-Step (@("run", "smart-rockets", "level-gen") + $Rest) }
    "campaign"    { Invoke-Step (@("run", "smart-rockets", "campaign") + $Rest) }
    "assets"      { Invoke-Step (@("run", "smart-rockets", "assets") + $Rest) }
    "guard"       { Invoke-Step (@("run", "smart-rockets", "guard") + $Rest) }
    "test"        { Invoke-Step (@("run", "pytest") + $Rest) }
    "lint" {
        Invoke-Step @("run", "ruff", "check", ".")
        Invoke-Step @("run", "ruff", "format", "--check", ".")
        Invoke-Step @("run", "mypy", "src")
    }
    "format" {
        Invoke-Step @("run", "ruff", "format", ".")
        Invoke-Step @("run", "ruff", "check", "--fix", ".")
    }
    "ci" {
        Invoke-Step @("run", "ruff", "check", ".")
        Invoke-Step @("run", "ruff", "format", "--check", ".")
        Invoke-Step @("run", "mypy", "src")
        Invoke-Step @("run", "smart-rockets", "guard")
        Invoke-Step @("run", "pytest")
        Invoke-Step @("run", "smart-rockets", "campaign")
        Invoke-Step @("run", "smart-rockets", "pipeline", "--config", "configs/smoke.toml", "--gates", "configs/gates_smoke.toml", "--run-id", "ci-smoke")
    }
    { $_ -in "help", "-h", "--help" } {
        @"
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
"@ | Write-Output
    }
    default { Write-Error "Unknown command: $Command (try: .\run.ps1 help)"; exit 2 }
}
