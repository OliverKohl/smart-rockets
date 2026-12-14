"""Autopilot, flight plan, fitness and evaluators."""

from __future__ import annotations

import numpy as np

from smart_rockets.agents.autopilot import AutopilotController, AutopilotParams, autopilot_schema
from smart_rockets.agents.autopilot_eval import AutopilotEvalConfig, AutopilotEvaluator
from smart_rockets.agents.flightplan import expand_actions, flightplan_schema
from smart_rockets.agents.human import keys_to_action
from smart_rockets.planning.analysis import analyze_level
from smart_rockets.sim.constants import LANDED
from smart_rockets.sim.generator import generate_level
from smart_rockets.sim.swarm import Swarm


def test_keys_to_action() -> None:
    assert keys_to_action(True, False, True).tolist() == [[1.0, 1.0]]
    assert keys_to_action(False, True, False).tolist() == [[0.0, -1.0]]
    assert keys_to_action(False, True, True).tolist() == [[0.0, 0.0]]


def test_autopilot_schema_has_32_genes() -> None:
    assert autopilot_schema().length == 32


def test_autopilot_lands_easy_levels_with_a_decent_genome() -> None:
    schema = autopilot_schema()
    rng = np.random.Generator(np.random.PCG64(0))
    genomes = schema.random(rng, 60)
    level = generate_level(0, difficulty=1)
    analysis = analyze_level(level)
    swarm = Swarm(level, 60, analysis)
    controller = AutopilotController(swarm, analysis, AutopilotParams.from_genomes(schema, genomes))
    for _ in range(level.max_ticks):
        if swarm.all_done:
            break
        swarm.step(controller.act())
    assert (swarm.status == LANDED).any()
    assert np.isfinite(swarm.game_score()).all()


def test_flightplan_expand_is_bounded() -> None:
    schema = flightplan_schema(10)
    rng = np.random.Generator(np.random.PCG64(1))
    genomes = schema.random(rng, 4)
    actions = expand_actions(genomes, 300)
    assert actions.shape == (4, 300, 2)
    assert (actions[..., 0] >= 0).all() and (actions[..., 0] <= 1).all()
    assert (np.abs(actions[..., 1]) <= 1).all()


def test_evaluator_returns_consistent_result() -> None:
    cfg = AutopilotEvalConfig(levels_per_generation=2, workers=1, seed=0)
    evaluator = AutopilotEvaluator(cfg)
    genomes = autopilot_schema().random(np.random.Generator(np.random.PCG64(0)), 12)
    session = evaluator.begin(genomes, 0)
    while not session.finished:
        session.advance(600)
    result = session.result()
    assert result.fitness.shape == (12,)
    assert result.descriptors.shape[0] == 12
    assert ((result.success >= 0) & (result.success <= 1)).all()
    again = evaluator.begin(genomes, 0)
    while not again.finished:
        again.advance(600)
    assert np.array_equal(again.result().fitness, result.fitness)
