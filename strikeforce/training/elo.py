"""Elo rating system for tracking agent strength over training."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from strikeforce.core.rules import RuleSet


@dataclass
class EloSnapshot:
    """A saved model snapshot with its Elo rating."""
    timestep: int
    model_path: str
    elo: float = 1500.0


def should_snapshot(timestep: int, last_snapshot_step: int) -> bool:
    """Determine if we should save a new Elo snapshot at this timestep.

    Decaying schedule:
    - Every 5k steps for first 50k
    - Every 25k steps for 50k-200k
    - Every 50k steps after 200k
    """
    if timestep <= last_snapshot_step:
        return False

    if timestep <= 50_000:
        interval = 5_000
    elif timestep <= 200_000:
        interval = 25_000
    else:
        interval = 50_000

    # Check if we've crossed an interval boundary since last snapshot
    prev_bucket = last_snapshot_step // interval
    curr_bucket = timestep // interval
    return curr_bucket > prev_bucket


def compute_elo_update(
    rating_a: float, rating_b: float, score_a: float, k: float = 32.0,
) -> tuple[float, float]:
    """Standard Elo formula. Returns (new_rating_a, new_rating_b).

    score_a: 1.0 for win, 0.5 for draw, 0.0 for loss.
    """
    expected_a = 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))
    expected_b = 1.0 - expected_a

    new_a = rating_a + k * (score_a - expected_a)
    new_b = rating_b + k * ((1.0 - score_a) - expected_b)
    return new_a, new_b


def evaluate_against_snapshot(
    current_model,
    snapshot_path: str,
    rules: "RuleSet",
    n_games: int = 20,
) -> float:
    """Play current model vs a snapshot and return win rate for current model.

    Returns: score in [0, 1] (1.0 = all wins, 0.5 = even, 0.0 = all losses).
    """
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from strikeforce.core.units import Faction
    from strikeforce.gym_env.env import StrikeForceEnv
    from strikeforce.gym_env.opponents import SelfPlayOpponent
    from strikeforce.gym_env.action import get_action_mask
    from strikeforce.gym_env.observation import encode_observation
    from strikeforce.core.game_state import PassAction
    from strikeforce.gym_env.action import decode_action

    # Load snapshot model
    snapshot_model = MaskablePPO.load(snapshot_path)

    score = 0.0
    for game_idx in range(n_games):
        from strikeforce.core.game_engine import GameEngine
        engine = GameEngine.new_game(rules)

        max_steps = 2000
        steps = 0
        while not engine.game_over and steps < max_steps:
            faction = engine.phase.faction
            if faction is None:
                break

            legal = engine.get_legal_actions()
            if not legal:
                engine.apply_action(PassAction())
                steps += 1
                continue

            # Current model plays Soviet, snapshot plays US
            model = current_model if faction == Faction.SOVIET else snapshot_model
            obs = encode_observation(engine, faction)
            mask = get_action_mask(engine)
            action_idx, _ = model.predict(obs, deterministic=False, action_masks=mask)
            action = decode_action(int(action_idx), engine)
            if action not in legal:
                action = PassAction()

            engine.apply_action(action)
            steps += 1

        if engine.winner == Faction.SOVIET:
            score += 1.0
        elif engine.winner is None:
            score += 0.5

    return score / n_games
