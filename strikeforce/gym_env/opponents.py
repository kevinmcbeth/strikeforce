"""Opponent strategies for the gym environment."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any, TYPE_CHECKING

import numpy as np

from strikeforce.core.game_state import Action, PassAction, MoveAction, CombatDeclareAction
from strikeforce.core.hex_grid import hex_distance

if TYPE_CHECKING:
    from strikeforce.core.game_engine import GameEngine


class Opponent(ABC):
    @abstractmethod
    def choose_action(self, engine: GameEngine, legal_actions: list[Action]) -> Action:
        ...


class RandomOpponent(Opponent):
    """Makes random but reasonable decisions.

    Each unit independently decides how many hexes to move (0 to MP),
    then passes. Doesn't always burn all MP.
    """

    def __init__(self) -> None:
        # Track which units have "decided" to stop moving this phase
        self._done_units: set[int] = set()
        self._last_phase = None

    def choose_action(self, engine: GameEngine, legal_actions: list[Action]) -> Action:
        # Reset tracking on phase change
        if engine.phase != self._last_phase:
            self._done_units.clear()
            self._last_phase = engine.phase

        if not engine.phase.is_movement:
            return random.choice(legal_actions)

        # Filter out moves for units that decided to stop
        move_actions = [
            a for a in legal_actions
            if isinstance(a, MoveAction) and a.unit_id not in self._done_units
        ]

        if not move_actions:
            self._done_units.clear()
            return PassAction()

        # Pick a random unit that still wants to move
        unit_ids = list({a.unit_id for a in move_actions})
        chosen_unit = random.choice(unit_ids)
        unit_moves = [a for a in move_actions if a.unit_id == chosen_unit]

        # Each step, 30% chance the unit decides to stop early
        if random.random() < 0.3:
            self._done_units.add(chosen_unit)
            # If all units are done, pass
            remaining = [a for a in move_actions if a.unit_id not in self._done_units]
            if not remaining:
                self._done_units.clear()
                return PassAction()
            # Pick a different unit
            other_moves = [a for a in move_actions if a.unit_id not in self._done_units]
            if other_moves:
                return random.choice(other_moves)
            self._done_units.clear()
            return PassAction()

        return random.choice(unit_moves)


class PassOpponent(Opponent):
    """Always passes (never moves or attacks). Useful as a baseline."""

    def choose_action(self, engine: GameEngine, legal_actions: list[Action]) -> Action:
        for a in legal_actions:
            if isinstance(a, PassAction):
                return a
        return legal_actions[0]


class AggressiveOpponent(Opponent):
    """Moves toward towns, attacks when possible, but stops units that reach a goal."""

    def __init__(self) -> None:
        self._done_units: set[int] = set()
        self._last_phase = None

    def choose_action(self, engine: GameEngine, legal_actions: list[Action]) -> Action:
        # Reset tracking on phase change
        if engine.phase != self._last_phase:
            self._done_units.clear()
            self._last_phase = engine.phase

        # Combat: prefer declaring attacks
        combat_actions = [a for a in legal_actions if isinstance(a, CombatDeclareAction)]
        if combat_actions:
            return max(combat_actions, key=lambda a: len(a.attacker_ids))

        if not engine.phase.is_movement:
            return random.choice(legal_actions)

        faction = engine.phase.faction
        towns = engine.game_map.towns()

        # Filter out done units
        move_actions = [
            a for a in legal_actions
            if isinstance(a, MoveAction) and a.unit_id not in self._done_units
        ]

        if not move_actions:
            self._done_units.clear()
            return PassAction()

        # For each movable unit, check if it's already on a target town
        unit_ids = list({a.unit_id for a in move_actions})
        for uid in unit_ids:
            unit = engine.registry.get(uid)
            if unit and unit.position:
                occupant = engine.registry.faction_at(unit.position)
                terrain = engine.game_map.terrain_at(unit.position)
                from strikeforce.core.terrain import TerrainType
                # If sitting on a town we control, stop
                if terrain == TerrainType.TOWN and occupant == faction:
                    self._done_units.add(uid)

        # Re-filter
        move_actions = [
            a for a in move_actions if a.unit_id not in self._done_units
        ]
        if not move_actions:
            self._done_units.clear()
            return PassAction()

        # Pick the move that gets closest to an uncontrolled/enemy town
        def town_priority(action: MoveAction) -> float:
            best = float("inf")
            for town in towns:
                occupant = engine.registry.faction_at(town)
                if occupant != faction:
                    d = hex_distance(action.destination, town)
                    best = min(best, d)
            return best

        best_move = min(move_actions, key=town_priority)

        # If best move doesn't improve position, 50% chance to stop that unit
        unit = engine.registry.get(best_move.unit_id)
        if unit and unit.position:
            current_best = float("inf")
            for town in towns:
                occupant = engine.registry.faction_at(town)
                if occupant != faction:
                    current_best = min(current_best, hex_distance(unit.position, town))
            if town_priority(best_move) >= current_best and random.random() < 0.5:
                self._done_units.add(best_move.unit_id)
                remaining = [a for a in move_actions if a.unit_id not in self._done_units]
                if remaining:
                    return min(remaining, key=town_priority)
                self._done_units.clear()
                return PassAction()

        return best_move


class SelfPlayOpponent(Opponent):
    """Opponent that uses a frozen copy of a MaskablePPO model.

    The model is periodically updated by calling `update_model()`.
    Plays from the opponent faction's perspective.
    """

    def __init__(self, faction: Any = None) -> None:
        self._model = None
        self._faction = faction  # Faction this opponent plays AS

    def set_model(self, model: Any) -> None:
        """Update the frozen model copy. Call periodically during training."""
        import copy
        import io
        # Save/load to create a true copy without sharing parameters
        if model is not None:
            buf = io.BytesIO()
            model.save(buf)
            buf.seek(0)
            from sb3_contrib import MaskablePPO
            self._model = MaskablePPO.load(buf)

    @property
    def has_model(self) -> bool:
        return self._model is not None

    def choose_action(self, engine: 'GameEngine', legal_actions: list[Action]) -> Action:
        if self._model is None:
            # Fall back to random until first model snapshot
            return random.choice(legal_actions)

        from strikeforce.gym_env.observation import encode_observation
        from strikeforce.gym_env.action import get_action_mask, decode_action

        faction = self._faction or engine.phase.faction
        obs = encode_observation(engine, faction)
        mask = get_action_mask(engine)

        action_idx, _ = self._model.predict(obs, deterministic=False, action_masks=mask)
        action = decode_action(int(action_idx), engine)

        if action in legal_actions:
            return action
        return random.choice(legal_actions)
