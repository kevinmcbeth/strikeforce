"""Reward shaping for RL training."""

from __future__ import annotations

from strikeforce.core.units import Faction
from strikeforce.core.game_engine import GameEngine


def compute_reward(
    engine: GameEngine,
    agent_faction: Faction,
    prev_town_count: int,
    prev_unit_count: int,
    prev_enemy_count: int,
) -> float:
    """Compute shaped reward for the agent.

    Args:
        engine: Current game state.
        agent_faction: The faction the agent controls.
        prev_town_count: Towns held before this step.
        prev_unit_count: Agent's active units before this step.
        prev_enemy_count: Enemy active units before this step.

    Returns:
        Float reward.
    """
    reward = 0.0
    enemy_faction = agent_faction.opponent

    # Town control shaping
    current_towns = sum(
        1 for town in engine.game_map.towns()
        if engine.registry.faction_at(town) == agent_faction
    )
    town_delta = current_towns - prev_town_count
    reward += town_delta * 2.0  # +2 per town gained, -2 per town lost

    # Unit preservation / elimination shaping
    current_units = len(engine.registry.active_units(agent_faction))
    current_enemy = len(engine.registry.active_units(enemy_faction))
    unit_delta = current_units - prev_unit_count
    enemy_delta = current_enemy - prev_enemy_count
    reward += unit_delta * 0.5   # -0.5 per unit lost
    reward -= enemy_delta * 0.5  # +0.5 per enemy eliminated

    # Terminal reward
    if engine.game_over:
        if engine.winner == agent_faction:
            reward += 10.0
        elif engine.winner == enemy_faction:
            reward -= 10.0
        # Draw: small negative to encourage winning
        else:
            reward -= 1.0

    # Small step penalty to encourage decisive play
    reward -= 0.001

    return reward
