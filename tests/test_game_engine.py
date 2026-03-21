"""Tests for game engine state transitions."""

import pytest

from strikeforce.core.hex_grid import Hex, hex_neighbors
from strikeforce.core.units import Faction, UnitType
from strikeforce.core.rules import RuleSet
from strikeforce.core.game_state import (
    GamePhase,
    MoveAction,
    PassAction,
    CombatDeclareAction,
)
from strikeforce.core.game_engine import GameEngine


class TestNewGame:
    def test_basic_game_starts_soviet_movement(self):
        engine = GameEngine.new_game(RuleSet.basic())
        assert engine.phase == GamePhase.SOVIET_MOVEMENT
        assert engine.turn == 1
        assert not engine.game_over

    def test_basic_game_has_10_units(self):
        engine = GameEngine.new_game(RuleSet.basic())
        assert len(engine.registry.all_units()) == 10

    def test_units_per_side(self):
        engine = GameEngine.new_game(RuleSet.basic())
        assert len(engine.registry.active_units(Faction.SOVIET)) == 6
        assert len(engine.registry.active_units(Faction.US)) == 4


class TestMovement:
    def test_basic_movement(self):
        engine = GameEngine.new_game(RuleSet.basic())
        soviet_units = engine.registry.active_units(Faction.SOVIET)
        unit = soviet_units[0]
        neighbors = hex_neighbors(unit.position)
        # Find a valid move
        for n in neighbors:
            action = MoveAction(unit_id=unit.id, destination=n)
            legal = engine.get_legal_actions()
            if action in legal:
                old_pos = unit.position
                engine.apply_action(action)
                assert unit.position == n
                assert unit.mp_remaining < unit.movement
                return
        pytest.skip("No valid move found for first unit")

    def test_cannot_move_enemy_unit(self):
        engine = GameEngine.new_game(RuleSet.basic())
        us_units = engine.registry.active_units(Faction.US)
        unit = us_units[0]
        neighbors = hex_neighbors(unit.position)
        with pytest.raises(ValueError, match="Not your unit"):
            engine.apply_action(MoveAction(unit_id=unit.id, destination=neighbors[0]))

    def test_pass_ends_movement_phase(self):
        engine = GameEngine.new_game(RuleSet.basic())
        engine.apply_action(PassAction())
        # Should advance past movement to combat declare
        assert engine.phase == GamePhase.SOVIET_COMBAT_DECLARE


class TestPhaseTransitions:
    def test_full_soviet_turn(self):
        """Pass through all Soviet phases."""
        engine = GameEngine.new_game(RuleSet.basic())
        assert engine.phase == GamePhase.SOVIET_MOVEMENT
        engine.apply_action(PassAction())  # End movement
        assert engine.phase == GamePhase.SOVIET_COMBAT_DECLARE
        engine.apply_action(PassAction())  # End combat declare (no combats)
        # Should skip resolve and retreat, land on US movement
        assert engine.phase == GamePhase.US_MOVEMENT

    def test_full_turn_cycle(self):
        """Pass through all phases for one complete turn."""
        engine = GameEngine.new_game(RuleSet.basic())
        # Soviet
        engine.apply_action(PassAction())  # movement
        engine.apply_action(PassAction())  # combat
        # US
        assert engine.phase == GamePhase.US_MOVEMENT
        engine.apply_action(PassAction())  # movement
        engine.apply_action(PassAction())  # combat
        # Should be turn 2
        assert engine.turn == 2
        assert engine.phase == GamePhase.SOVIET_MOVEMENT

    def test_game_ends_after_max_turns(self):
        engine = GameEngine.new_game(RuleSet.basic())
        # Play through 4 turns
        for _ in range(4):
            engine.apply_action(PassAction())  # soviet movement
            engine.apply_action(PassAction())  # soviet combat
            engine.apply_action(PassAction())  # us movement
            engine.apply_action(PassAction())  # us combat
        assert engine.game_over
        assert engine.phase == GamePhase.GAME_OVER


class TestLegalActions:
    def test_movement_includes_pass(self):
        engine = GameEngine.new_game(RuleSet.basic())
        legal = engine.get_legal_actions()
        assert PassAction() in legal

    def test_no_actions_when_game_over(self):
        engine = GameEngine.new_game(RuleSet.basic())
        engine.game_over = True
        assert engine.get_legal_actions() == []

    def test_movement_actions_are_valid_neighbors(self):
        engine = GameEngine.new_game(RuleSet.basic())
        legal = engine.get_legal_actions()
        for action in legal:
            if isinstance(action, MoveAction):
                unit = engine.registry.get(action.unit_id)
                assert unit is not None
                assert unit.faction == Faction.SOVIET
                assert action.destination.in_bounds()


class TestForestImpassableBasic:
    def test_forest_blocks_movement_basic(self):
        """In basic rules, forest hexes are impassable."""
        engine = GameEngine.new_game(RuleSet.basic())
        legal = engine.get_legal_actions()
        forest_hexes = set(engine.game_map.forests())
        for action in legal:
            if isinstance(action, MoveAction):
                assert action.destination not in forest_hexes
