"""Input handling: mouse/keyboard -> game actions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from strikeforce.core.hex_grid import Hex, hex_distance, hex_neighbors
from strikeforce.core.units import Faction, Unit
from strikeforce.core.game_state import (
    Action,
    MoveAction,
    CombatDeclareAction,
    RetreatAction,
    PassAction,
)

if TYPE_CHECKING:
    from strikeforce.core.game_engine import GameEngine
    from strikeforce.ui.renderer import HexRenderer


class InputHandler:
    """Translates UI interactions into game actions."""

    def __init__(self) -> None:
        self.selected_unit: Unit | None = None
        # Combat declaration state
        self.pending_attacker_ids: list[int] = []
        self.pending_target: Hex | None = None

    def reset(self) -> None:
        self.selected_unit = None
        self.pending_attacker_ids.clear()
        self.pending_target = None

    def handle_click(
        self,
        pixel_x: float,
        pixel_y: float,
        engine: GameEngine,
        renderer: HexRenderer,
    ) -> Action | None:
        """Process a mouse click, return an Action or None."""
        clicked_hex = renderer.pixel_to_hex(pixel_x, pixel_y)
        if clicked_hex is None:
            return None

        if engine.phase.is_movement:
            return self._handle_movement_click(clicked_hex, engine)
        elif engine.phase.is_combat_declare:
            return self._handle_combat_click(clicked_hex, engine)
        elif engine.phase.is_retreat:
            return self._handle_retreat_click(clicked_hex, engine)
        return None

    def handle_space(self, engine: GameEngine) -> Action | None:
        """Space bar = pass/end phase."""
        if engine.phase.is_combat_declare and self.pending_attacker_ids and self.pending_target:
            # Submit the pending combat declaration first
            action = CombatDeclareAction(
                attacker_ids=tuple(self.pending_attacker_ids),
                target_hex=self.pending_target,
            )
            self.pending_attacker_ids.clear()
            self.pending_target = None
            self.selected_unit = None
            return action
        self.reset()
        return PassAction()

    def handle_enter(self, engine: GameEngine) -> Action | None:
        """Enter = confirm pending combat declaration."""
        if engine.phase.is_combat_declare and self.pending_attacker_ids and self.pending_target:
            action = CombatDeclareAction(
                attacker_ids=tuple(self.pending_attacker_ids),
                target_hex=self.pending_target,
            )
            self.pending_attacker_ids.clear()
            self.pending_target = None
            self.selected_unit = None
            return action
        return None

    def handle_escape(self) -> None:
        """Cancel current selection."""
        self.reset()

    def _handle_movement_click(self, h: Hex, engine: GameEngine) -> Action | None:
        faction = engine.phase.faction
        units_at = engine.registry.units_at(h)

        # Clicked on own unit -> select it
        friendly = [u for u in units_at if u.faction == faction and u.mp_remaining > 0]
        if friendly:
            if self.selected_unit and self.selected_unit in friendly:
                # Clicking selected unit again -> deselect
                self.selected_unit = None
            else:
                self.selected_unit = friendly[0]
            return None

        # Clicked on empty/accessible hex with a unit selected -> try to move
        if self.selected_unit and self.selected_unit.is_active():
            action = MoveAction(unit_id=self.selected_unit.id, destination=h)
            legal = engine.get_legal_actions()
            if action in legal:
                return action

        return None

    def _handle_combat_click(self, h: Hex, engine: GameEngine) -> Action | None:
        faction = engine.phase.faction
        enemy_faction = faction.opponent
        units_at = engine.registry.units_at(h)

        # Check if clicking on own unit to toggle as attacker
        friendly = [u for u in units_at if u.faction == faction]
        if friendly:
            unit = friendly[0]
            # Check if already assigned in a committed combat
            already_committed = set()
            for c in engine.pending_combats:
                already_committed.update(c.attacker_ids)
            if unit.id in already_committed:
                return None

            if unit.id in self.pending_attacker_ids:
                self.pending_attacker_ids.remove(unit.id)
            else:
                # Only allow if adjacent to pending target, or if no target yet
                if self.pending_target:
                    if hex_distance(unit.position, self.pending_target) == 1:
                        self.pending_attacker_ids.append(unit.id)
                else:
                    self.pending_attacker_ids.append(unit.id)
            self.selected_unit = unit
            return None

        # Check if clicking on enemy unit to set as target
        enemies = [u for u in units_at if u.faction == enemy_faction]
        if enemies:
            already_targeted = {c.target_hex for c in engine.pending_combats}
            if h in already_targeted:
                return None

            if self.pending_target and self.pending_target != h:
                # Switching target, clear attackers
                self.pending_attacker_ids.clear()

            self.pending_target = h

            # If we had attackers selected, check adjacency
            valid = [aid for aid in self.pending_attacker_ids
                     if hex_distance(engine.registry.get(aid).position, h) == 1]
            self.pending_attacker_ids = valid

            # If we have valid attackers, auto-submit
            if self.pending_attacker_ids:
                action = CombatDeclareAction(
                    attacker_ids=tuple(self.pending_attacker_ids),
                    target_hex=self.pending_target,
                )
                # Validate
                legal = engine.get_legal_actions()
                if action in legal:
                    self.pending_attacker_ids.clear()
                    self.pending_target = None
                    self.selected_unit = None
                    return action

            return None

        return None

    def _handle_retreat_click(self, h: Hex, engine: GameEngine) -> Action | None:
        if not engine.retreating_units:
            return None

        # First retreating unit
        unit_id = engine.retreating_units[0]
        action = RetreatAction(unit_id=unit_id, destination=h)
        legal = engine.get_legal_actions()
        if action in legal:
            return action
        return None

    def get_highlighted_hexes(self, engine: GameEngine) -> dict[Hex, str]:
        """Return hexes to highlight based on current selection/phase."""
        highlights: dict[Hex, str] = {}

        if engine.phase.is_movement and self.selected_unit and self.selected_unit.is_active():
            legal = engine.get_legal_actions()
            for action in legal:
                if isinstance(action, MoveAction) and action.unit_id == self.selected_unit.id:
                    highlights[action.destination] = "move"

        elif engine.phase.is_combat_declare:
            # Highlight possible attack targets
            faction = engine.phase.faction
            enemy_faction = faction.opponent
            for enemy in engine.registry.active_units(enemy_faction):
                already_targeted = {c.target_hex for c in engine.pending_combats}
                if enemy.position not in already_targeted:
                    for friendly in engine.registry.active_units(faction):
                        if hex_distance(friendly.position, enemy.position) == 1:
                            highlights[enemy.position] = "attack"
                            break

        elif engine.phase.is_retreat and engine.retreating_units:
            unit_id = engine.retreating_units[0]
            legal = engine.get_legal_actions()
            for action in legal:
                if isinstance(action, RetreatAction) and action.unit_id == unit_id:
                    highlights[action.destination] = "retreat"

        return highlights
