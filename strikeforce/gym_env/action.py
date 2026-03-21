"""Flat action space with action masking."""

from __future__ import annotations

import numpy as np

from strikeforce.core.hex_grid import Hex, COLS, ROWS, hex_neighbors
from strikeforce.core.game_state import (
    Action,
    MoveAction,
    CombatDeclareAction,
    RetreatAction,
    PassAction,
)
from strikeforce.core.game_engine import GameEngine


# Action encoding:
# 0: PassAction
# 1..N_MOVE: MoveAction(unit_id, dest) -- unit_id * 6_neighbors + neighbor_idx
# N_MOVE+1..N_COMBAT: CombatDeclareAction (simplified: one attacker vs one target)
# N_COMBAT+1..N_RETREAT: RetreatAction(unit_id, dest)
#
# For simplicity: MAX_UNITS=20, MAX_NEIGHBORS=6
# Move actions:  20 * 6 = 120
# Combat actions: 20 * 20 = 400 (attacker_id * 20 + defender_slot)
# Retreat actions: 20 * 6 = 120
# Total: 1 + 120 + 400 + 120 = 641

MAX_UNITS = 20
MAX_NEIGHBORS = 6

PASS_OFFSET = 0
MOVE_OFFSET = 1
MOVE_SIZE = MAX_UNITS * MAX_NEIGHBORS  # 120
COMBAT_OFFSET = MOVE_OFFSET + MOVE_SIZE  # 121
COMBAT_SIZE = MAX_UNITS * MAX_UNITS  # 400
RETREAT_OFFSET = COMBAT_OFFSET + COMBAT_SIZE  # 521
RETREAT_SIZE = MAX_UNITS * MAX_NEIGHBORS  # 120
TOTAL_ACTIONS = RETREAT_OFFSET + RETREAT_SIZE  # 641


def _neighbor_index(unit_pos: Hex, dest: Hex) -> int | None:
    """Map a destination hex to a neighbor index (0-5) relative to unit position."""
    neighbors = hex_neighbors(unit_pos)
    for i, n in enumerate(neighbors):
        if n == dest:
            return i
    return None


def _defender_slot(engine: GameEngine, target_hex: Hex) -> int | None:
    """Map a target hex's defender to a unit slot index."""
    all_units = engine.registry.all_units()
    defenders = engine.registry.units_at(target_hex)
    if not defenders:
        return None
    defender = defenders[0]
    for i, u in enumerate(all_units[:MAX_UNITS]):
        if u.id == defender.id:
            return i
    return None


def encode_action(action: Action, engine: GameEngine) -> int:
    """Convert a game Action to a flat action index."""
    if isinstance(action, PassAction):
        return PASS_OFFSET

    if isinstance(action, MoveAction):
        unit = engine.registry.get(action.unit_id)
        if unit is None:
            return PASS_OFFSET
        # Find unit slot
        all_units = engine.registry.all_units()
        unit_slot = None
        for i, u in enumerate(all_units[:MAX_UNITS]):
            if u.id == action.unit_id:
                unit_slot = i
                break
        if unit_slot is None:
            return PASS_OFFSET
        ni = _neighbor_index(unit.position, action.destination)
        if ni is None:
            return PASS_OFFSET
        return MOVE_OFFSET + unit_slot * MAX_NEIGHBORS + ni

    if isinstance(action, CombatDeclareAction):
        # Encode as first attacker vs defender slot
        all_units = engine.registry.all_units()
        attacker_slot = None
        for i, u in enumerate(all_units[:MAX_UNITS]):
            if u.id == action.attacker_ids[0]:
                attacker_slot = i
                break
        if attacker_slot is None:
            return PASS_OFFSET
        def_slot = _defender_slot(engine, action.target_hex)
        if def_slot is None:
            return PASS_OFFSET
        return COMBAT_OFFSET + attacker_slot * MAX_UNITS + def_slot

    if isinstance(action, RetreatAction):
        unit = engine.registry.get(action.unit_id)
        if unit is None:
            return PASS_OFFSET
        all_units = engine.registry.all_units()
        unit_slot = None
        for i, u in enumerate(all_units[:MAX_UNITS]):
            if u.id == action.unit_id:
                unit_slot = i
                break
        if unit_slot is None:
            return PASS_OFFSET
        ni = _neighbor_index(unit.position, action.destination)
        if ni is None:
            return PASS_OFFSET
        return RETREAT_OFFSET + unit_slot * MAX_NEIGHBORS + ni

    return PASS_OFFSET


def decode_action(action_idx: int, engine: GameEngine) -> Action:
    """Convert a flat action index back to a game Action."""
    if action_idx == PASS_OFFSET:
        return PassAction()

    all_units = engine.registry.all_units()

    if MOVE_OFFSET <= action_idx < COMBAT_OFFSET:
        idx = action_idx - MOVE_OFFSET
        unit_slot = idx // MAX_NEIGHBORS
        neighbor_idx = idx % MAX_NEIGHBORS
        if unit_slot < len(all_units) and unit_slot < MAX_UNITS:
            unit = all_units[unit_slot]
            if unit.is_active() and unit.position:
                neighbors = hex_neighbors(unit.position)
                if neighbor_idx < len(neighbors):
                    return MoveAction(unit_id=unit.id, destination=neighbors[neighbor_idx])
        return PassAction()

    if COMBAT_OFFSET <= action_idx < RETREAT_OFFSET:
        idx = action_idx - COMBAT_OFFSET
        attacker_slot = idx // MAX_UNITS
        defender_slot = idx % MAX_UNITS
        if (attacker_slot < len(all_units) and defender_slot < len(all_units)
                and attacker_slot < MAX_UNITS and defender_slot < MAX_UNITS):
            attacker = all_units[attacker_slot]
            defender = all_units[defender_slot]
            if attacker.is_active() and defender.is_active() and defender.position:
                return CombatDeclareAction(
                    attacker_ids=(attacker.id,),
                    target_hex=defender.position,
                )
        return PassAction()

    if RETREAT_OFFSET <= action_idx < TOTAL_ACTIONS:
        idx = action_idx - RETREAT_OFFSET
        unit_slot = idx // MAX_NEIGHBORS
        neighbor_idx = idx % MAX_NEIGHBORS
        if unit_slot < len(all_units) and unit_slot < MAX_UNITS:
            unit = all_units[unit_slot]
            if unit.is_active() and unit.position:
                neighbors = hex_neighbors(unit.position)
                if neighbor_idx < len(neighbors):
                    return RetreatAction(unit_id=unit.id, destination=neighbors[neighbor_idx])
        return PassAction()

    return PassAction()


def get_action_mask(engine: GameEngine) -> np.ndarray:
    """Generate a boolean mask over the flat action space."""
    mask = np.zeros(TOTAL_ACTIONS, dtype=np.bool_)
    legal = engine.get_legal_actions()

    for action in legal:
        idx = encode_action(action, engine)
        mask[idx] = True

    # Always allow pass if any legal action exists
    if legal:
        mask[PASS_OFFSET] = True

    return mask
