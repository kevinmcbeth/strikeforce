"""Episode-level metrics extraction from the game engine."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from strikeforce.core.hex_grid import COLS, ROWS
from strikeforce.core.terrain import TerrainType
from strikeforce.core.units import Faction

if TYPE_CHECKING:
    from strikeforce.core.game_engine import GameEngine


def extract_episode_metrics(engine: GameEngine) -> dict:
    """Extract rich metrics from a completed game engine state.

    Called at episode end in the environment. Returns a flat dict
    suitable for serialization through SubprocVecEnv info dicts.
    """
    # Town control
    towns = engine.game_map.towns()
    soviet_towns = sum(
        1 for t in towns if engine.registry.faction_at(t) == Faction.SOVIET
    )
    us_towns = sum(
        1 for t in towns if engine.registry.faction_at(t) == Faction.US
    )

    # Surviving units
    soviet_alive = len(engine.registry.active_units(Faction.SOVIET))
    us_alive = len(engine.registry.active_units(Faction.US))

    # Unit end positions as flat arrays for serialization
    soviet_positions = []
    us_positions = []
    for unit in engine.registry.active_units(Faction.SOVIET):
        if unit.position is not None:
            soviet_positions.append((unit.position.col, unit.position.row))
    for unit in engine.registry.active_units(Faction.US):
        if unit.position is not None:
            us_positions.append((unit.position.col, unit.position.row))

    # Position heatmap arrays (9x8 grids)
    position_heatmap = np.zeros((COLS, ROWS), dtype=np.float32)
    for col, row in soviet_positions + us_positions:
        position_heatmap[col, row] += 1.0

    return {
        "game_length": engine.turn,
        "soviet_towns": soviet_towns,
        "us_towns": us_towns,
        "soviet_units_surviving": soviet_alive,
        "us_units_surviving": us_alive,
        "soviet_positions": soviet_positions,
        "us_positions": us_positions,
        "position_heatmap": position_heatmap,
        "winner": engine.winner.name if engine.winner else "DRAW",
    }
