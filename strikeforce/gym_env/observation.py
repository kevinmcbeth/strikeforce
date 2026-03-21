"""State to observation tensor encoding."""

from __future__ import annotations

import numpy as np
import gymnasium

from strikeforce.core.hex_grid import Hex, COLS, ROWS, all_hexes
from strikeforce.core.terrain import TerrainType
from strikeforce.core.units import Faction
from strikeforce.core.game_state import GamePhase
from strikeforce.core.game_engine import GameEngine


# Board channels: terrain(3), friendly_units, enemy_units, friendly_zoc, enemy_zoc, mp_map
NUM_BOARD_CHANNELS = 8
MAX_UNITS = 20
UNIT_FEATURES = 9  # exists, faction, type, atk, def, mp, disrupted, col, row
NUM_PHASES = len(GamePhase) - 1  # exclude GAME_OVER


def get_observation_space() -> gymnasium.spaces.Dict:
    return gymnasium.spaces.Dict({
        "board": gymnasium.spaces.Box(
            low=0.0, high=1.0,
            shape=(COLS, ROWS, NUM_BOARD_CHANNELS),
            dtype=np.float32,
        ),
        "prev_board": gymnasium.spaces.Box(
            low=0.0, high=1.0,
            shape=(COLS, ROWS, NUM_BOARD_CHANNELS),
            dtype=np.float32,
        ),
        "units": gymnasium.spaces.Box(
            low=0.0, high=1.0,
            shape=(MAX_UNITS, UNIT_FEATURES),
            dtype=np.float32,
        ),
        "turn": gymnasium.spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
        "phase": gymnasium.spaces.Box(low=0.0, high=1.0, shape=(NUM_PHASES,), dtype=np.float32),
        "vp_soviet": gymnasium.spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
        "vp_us": gymnasium.spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
    })


def encode_observation(
    engine: GameEngine,
    agent_faction: Faction,
    prev_board: np.ndarray | None = None,
) -> dict:
    """Encode game state as observation dict for the given faction's perspective.

    Args:
        prev_board: Board observation from the previous step. If None, uses zeros
                    (e.g. at the start of an episode).
    """
    board = np.zeros((COLS, ROWS, NUM_BOARD_CHANNELS), dtype=np.float32)
    if prev_board is None:
        prev_board = np.zeros((COLS, ROWS, NUM_BOARD_CHANNELS), dtype=np.float32)

    # Channel 0-2: terrain one-hot (clear, forest, town)
    for h in all_hexes():
        t = engine.game_map.terrain_at(h)
        if t == TerrainType.CLEAR:
            board[h.col, h.row, 0] = 1.0
        elif t == TerrainType.FOREST:
            board[h.col, h.row, 1] = 1.0
        elif t == TerrainType.TOWN:
            board[h.col, h.row, 2] = 1.0

    # Channels 3-4: friendly/enemy unit presence
    for unit in engine.registry.all_units():
        if not unit.is_active():
            continue
        c, r = unit.position.col, unit.position.row
        if unit.faction == agent_faction:
            board[c, r, 3] = min(board[c, r, 3] + 0.5, 1.0)
        else:
            board[c, r, 4] = min(board[c, r, 4] + 0.5, 1.0)

    # Channels 5-6: friendly/enemy ZOC
    from strikeforce.core.zoc import compute_zoc
    friendly_zoc = compute_zoc(engine.registry, agent_faction)
    enemy_zoc = compute_zoc(engine.registry, agent_faction.opponent)
    for h in friendly_zoc:
        board[h.col, h.row, 5] = 1.0
    for h in enemy_zoc:
        board[h.col, h.row, 6] = 1.0

    # Channel 7: MP remaining (normalized) for friendly units
    for unit in engine.registry.active_units(agent_faction):
        if unit.position:
            board[unit.position.col, unit.position.row, 7] = unit.mp_remaining / max(unit.movement, 1)

    # Unit features
    units_obs = np.zeros((MAX_UNITS, UNIT_FEATURES), dtype=np.float32)
    all_units = engine.registry.all_units()
    for i, unit in enumerate(all_units[:MAX_UNITS]):
        if not unit.is_active():
            continue
        units_obs[i, 0] = 1.0  # exists
        units_obs[i, 1] = 1.0 if unit.faction == agent_faction else 0.0
        units_obs[i, 2] = unit.unit_type.value / 3.0
        units_obs[i, 3] = unit.attack / 5.0
        units_obs[i, 4] = unit.defense / 5.0
        units_obs[i, 5] = unit.mp_remaining / max(unit.movement, 1)
        units_obs[i, 6] = 1.0 if unit.disrupted else 0.0
        units_obs[i, 7] = unit.position.col / (COLS - 1)
        units_obs[i, 8] = unit.position.row / (ROWS - 1)

    # Scalars
    max_turns = max(engine.rules.max_turns, 1)

    # One-hot phase encoding
    phase_onehot = np.zeros(NUM_PHASES, dtype=np.float32)
    phase_idx = engine.phase.value - 1  # enum values are 1-based (auto())
    if 0 <= phase_idx < NUM_PHASES:
        phase_onehot[phase_idx] = 1.0

    return {
        "board": board,
        "prev_board": prev_board,
        "units": units_obs,
        "turn": np.array([engine.turn / max_turns], dtype=np.float32),
        "phase": phase_onehot,
        "vp_soviet": np.array([engine.vp_soviet / 10.0], dtype=np.float32),
        "vp_us": np.array([engine.vp_us / 10.0], dtype=np.float32),
    }
