"""Game engine: turn sequencing, action validation, state transitions."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

from strikeforce.core.hex_grid import Hex, hex_neighbors, hex_distance, reachable_hexes
from strikeforce.core.terrain import GameMap, TerrainType
from strikeforce.core.units import Faction, UnitType, Unit, UnitRegistry
from strikeforce.core.rules import RuleSet
from strikeforce.core.combat import (
    CombatDeclaration,
    CombatResult,
    get_crt_column_basic,
    get_crt_column_advanced,
    resolve_combat,
)
from strikeforce.core.zoc import compute_zoc, is_in_enemy_zoc
from strikeforce.core.scenarios import setup_units
from strikeforce.core.game_state import (
    GamePhase,
    Action,
    MoveAction,
    CombatDeclareAction,
    RetreatAction,
    PassAction,
    EventChoiceAction,
    TURN_PHASES,
    SOVIET_PHASES,
    US_PHASES,
)


@dataclass
class GameEngine:
    """Manages game state and validates/applies actions."""

    game_map: GameMap
    rules: RuleSet
    registry: UnitRegistry
    turn: int = 1
    phase: GamePhase = GamePhase.SOVIET_MOVEMENT
    phase_index: int = 1  # Index into TURN_PHASES (skip event for non-expert)
    game_over: bool = False
    winner: Faction | None = None
    # Combat state
    pending_combats: list[CombatDeclaration] = field(default_factory=list)
    current_combat: CombatDeclaration | None = None
    current_combat_result: CombatResult | None = None
    retreating_units: list[int] = field(default_factory=list)
    # VP tracking (expert)
    vp_soviet: int = 0
    vp_us: int = 0
    # Combat log for metrics tracking
    combat_log: list[tuple[str, int]] = field(default_factory=list)

    @staticmethod
    def new_game(rules: RuleSet | None = None) -> GameEngine:
        """Create a new game with standard map and setup."""
        if rules is None:
            from strikeforce.core.rules import RuleSet
            rules = RuleSet.basic()

        game_map = GameMap.standard_map()
        registry = UnitRegistry()
        setup_units(registry, rules)

        engine = GameEngine(
            game_map=game_map,
            rules=rules,
            registry=registry,
        )
        # Skip event phase for non-expert
        if not rules.events_enabled:
            engine.phase = GamePhase.SOVIET_MOVEMENT
            engine.phase_index = 1
        else:
            engine.phase = GamePhase.SOVIET_EVENT
            engine.phase_index = 0
        return engine

    # -- Phase transitions --

    def _advance_phase(self) -> None:
        """Move to the next phase, handling turn rollovers."""
        self.phase_index += 1

        # Skip event phases if events not enabled
        while self.phase_index < len(TURN_PHASES):
            candidate = TURN_PHASES[self.phase_index]
            if candidate.is_event and not self.rules.events_enabled:
                self.phase_index += 1
                continue
            break

        if self.phase_index >= len(TURN_PHASES):
            # End of turn
            self.turn += 1
            if self.turn > self.rules.max_turns:
                self._end_game()
                return
            self.phase_index = 0
            # Skip event phase if needed
            if not self.rules.events_enabled:
                self.phase_index = 1
            # Reset movement points for all units
            for unit in self.registry.all_units():
                unit.reset_mp()

        self.phase = TURN_PHASES[self.phase_index]

        # Auto-skip combat declare if no combats possible
        if self.phase.is_combat_declare:
            self.pending_combats.clear()
        if self.phase.is_combat_resolve:
            if not self.pending_combats:
                self._advance_phase()
                return
        if self.phase.is_retreat:
            if not self.retreating_units:
                self._advance_phase()

    def _end_game(self) -> None:
        self.phase = GamePhase.GAME_OVER
        self.game_over = True
        self.winner = self._determine_winner()

    def _determine_winner(self) -> Faction | None:
        """Determine winner based on town control."""
        towns = self.game_map.towns()
        soviet_towns = 0
        us_towns = 0
        for town in towns:
            faction = self.registry.faction_at(town)
            if faction == Faction.SOVIET:
                soviet_towns += 1
            elif faction == Faction.US:
                us_towns += 1
        if soviet_towns >= 2:
            return Faction.SOVIET
        if us_towns >= 2:
            return Faction.US
        return None  # Draw

    # -- Movement cost --

    def _movement_cost(self, from_hex: Hex, to_hex: Hex) -> int | None:
        """Movement cost to enter to_hex from from_hex. None if impassable."""
        terrain = self.game_map.terrain_at(to_hex)
        if terrain == TerrainType.FOREST:
            if not self.rules.forest_passable:
                return None
            return self.rules.forest_mp_cost
        return 1  # Clear and Town cost 1 MP

    def _is_blocked(self, h: Hex, moving_faction: Faction) -> bool:
        """Check if a hex is blocked for entry."""
        # Can't enter hex occupied by enemy
        occupant = self.registry.faction_at(h)
        if occupant is not None and occupant != moving_faction:
            return True
        # Check stacking
        friendly_count = len([
            u for u in self.registry.units_at(h) if u.faction == moving_faction
        ])
        if friendly_count >= self.rules.max_stacking:
            return True
        return False

    # -- Legal actions --

    def get_legal_actions(self) -> list[Action]:
        """Return all legal actions for the current phase."""
        if self.game_over:
            return []

        if self.phase.is_movement:
            return self._legal_movement_actions()
        elif self.phase.is_combat_declare:
            return self._legal_combat_declare_actions()
        elif self.phase.is_combat_resolve:
            return []  # Resolution is automatic
        elif self.phase.is_retreat:
            return self._legal_retreat_actions()
        elif self.phase.is_event:
            return [PassAction()]  # Stub for now
        return []

    def _legal_movement_actions(self) -> list[Action]:
        faction = self.phase.faction
        assert faction is not None
        actions: list[Action] = [PassAction()]

        for unit in self.registry.active_units(faction):
            if unit.mp_remaining <= 0:
                continue

            for neighbor in hex_neighbors(unit.position):
                cost = self._movement_cost(unit.position, neighbor)
                if cost is None:
                    continue
                if self._is_blocked(neighbor, faction):
                    continue

                # ZOC-to-ZOC: can't move directly from one enemy ZOC hex to another
                if self.rules.zoc_enabled:
                    enemy_zoc = compute_zoc(self.registry, faction.opponent)
                    in_zoc_now = unit.position in enemy_zoc
                    in_zoc_dest = neighbor in enemy_zoc
                    if in_zoc_now and in_zoc_dest:
                        continue

                # Check if unit has enough MP (ZOC entry costs all remaining)
                effective_cost = cost
                if self.rules.zoc_enabled:
                    if neighbor in compute_zoc(self.registry, faction.opponent):
                        effective_cost = unit.mp_remaining  # Halt in ZOC

                if effective_cost <= unit.mp_remaining:
                    actions.append(MoveAction(unit_id=unit.id, destination=neighbor))

        return actions

    def _legal_combat_declare_actions(self) -> list[Action]:
        faction = self.phase.faction
        assert faction is not None
        actions: list[Action] = [PassAction()]

        enemy_faction = faction.opponent
        # Find enemy units adjacent to friendly units
        already_targeted = {c.target_hex for c in self.pending_combats}
        already_attacking = set()
        for c in self.pending_combats:
            already_attacking.update(c.attacker_ids)

        for enemy in self.registry.active_units(enemy_faction):
            if enemy.position in already_targeted:
                continue
            # Find all adjacent friendly units that haven't been assigned
            adjacent_attackers = []
            for friendly in self.registry.active_units(faction):
                if friendly.id in already_attacking:
                    continue
                if hex_distance(friendly.position, enemy.position) == 1:
                    adjacent_attackers.append(friendly.id)

            if not adjacent_attackers:
                continue

            # Generate all non-empty subsets of adjacent attackers
            for mask in range(1, 1 << len(adjacent_attackers)):
                attacker_ids = tuple(
                    adjacent_attackers[i]
                    for i in range(len(adjacent_attackers))
                    if mask & (1 << i)
                )
                actions.append(
                    CombatDeclareAction(
                        attacker_ids=attacker_ids,
                        target_hex=enemy.position,
                    )
                )

        return actions

    def _legal_retreat_actions(self) -> list[Action]:
        actions: list[Action] = []
        faction = self.phase.faction
        assert faction is not None

        for unit_id in self.retreating_units:
            unit = self.registry.get(unit_id)
            if unit is None or not unit.is_active():
                continue
            for neighbor in hex_neighbors(unit.position):
                # Can't retreat into enemy-occupied hex
                if self._is_blocked(neighbor, unit.faction):
                    continue
                # Can't retreat into enemy ZOC
                if self.rules.zoc_enabled:
                    if neighbor in compute_zoc(self.registry, faction.opponent):
                        continue
                terrain = self.game_map.terrain_at(neighbor)
                if terrain == TerrainType.FOREST and not self.rules.forest_passable:
                    continue
                actions.append(RetreatAction(unit_id=unit_id, destination=neighbor))

        # If no retreat possible, units are eliminated (handled in apply)
        if not actions:
            actions.append(PassAction())
        return actions

    # -- Apply actions --

    def apply_action(self, action: Action) -> None:
        """Apply an action and advance game state."""
        if self.game_over:
            raise ValueError("Game is over")

        if isinstance(action, PassAction):
            self._apply_pass()
        elif isinstance(action, MoveAction):
            self._apply_move(action)
        elif isinstance(action, CombatDeclareAction):
            self._apply_combat_declare(action)
        elif isinstance(action, RetreatAction):
            self._apply_retreat(action)
        elif isinstance(action, EventChoiceAction):
            self._apply_pass()  # Stub
        else:
            raise ValueError(f"Unknown action type: {type(action)}")

    def _apply_pass(self) -> None:
        """End current sub-phase."""
        if self.phase.is_combat_declare and self.pending_combats:
            # Move to resolution
            self._advance_phase()
            self._resolve_all_combats()
        else:
            self._advance_phase()

    def _apply_move(self, action: MoveAction) -> None:
        if not self.phase.is_movement:
            raise ValueError("Not in movement phase")

        unit = self.registry.get(action.unit_id)
        if unit is None or not unit.is_active():
            raise ValueError(f"Invalid unit {action.unit_id}")
        if unit.faction != self.phase.faction:
            raise ValueError("Not your unit")

        cost = self._movement_cost(unit.position, action.destination)
        if cost is None:
            raise ValueError("Impassable terrain")

        # ZOC halt
        effective_cost = cost
        if self.rules.zoc_enabled:
            enemy_zoc = compute_zoc(self.registry, unit.faction.opponent)
            if action.destination in enemy_zoc:
                effective_cost = unit.mp_remaining

        if effective_cost > unit.mp_remaining:
            raise ValueError("Insufficient movement points")

        unit.position = action.destination
        unit.mp_remaining -= effective_cost

    def _apply_combat_declare(self, action: CombatDeclareAction) -> None:
        if not self.phase.is_combat_declare:
            raise ValueError("Not in combat declaration phase")

        declaration = CombatDeclaration(
            attacker_ids=action.attacker_ids,
            target_hex=action.target_hex,
        )
        self.pending_combats.append(declaration)

    def _resolve_all_combats(self) -> None:
        """Resolve all pending combats. Advances to retreat phase if needed."""
        self.retreating_units.clear()

        for combat in self.pending_combats:
            attackers = [self.registry.get(uid) for uid in combat.attacker_ids]
            attackers = [a for a in attackers if a is not None and a.is_active()]
            defenders = self.registry.units_at(combat.target_hex)

            if not attackers or not defenders:
                continue

            # Determine CRT column
            if self.rules.use_strength_diff_crt:
                atk_strength = sum(a.attack for a in attackers)
                def_strength = sum(d.defense for d in defenders)
                # Forest defense bonus
                if self.game_map.terrain_at(combat.target_hex) == TerrainType.FOREST:
                    def_strength += self.rules.forest_defense_bonus
                column = get_crt_column_advanced(atk_strength, def_strength)
            else:
                column = get_crt_column_basic(len(attackers))

            result = resolve_combat(column)
            self.combat_log.append((result.name, len(attackers)))
            self._apply_combat_result(result, attackers, defenders, combat)

        self.pending_combats.clear()

        # If there are units that need to retreat, phase will be retreat
        # Otherwise advance past retreat
        if not self.retreating_units:
            self._advance_phase()

    def _apply_combat_result(
        self,
        result: CombatResult,
        attackers: list[Unit],
        defenders: list[Unit],
        combat: CombatDeclaration,
    ) -> None:
        if result == CombatResult.NE:
            pass
        elif result == CombatResult.DR:
            for d in defenders:
                self.retreating_units.append(d.id)
        elif result == CombatResult.DE:
            for d in defenders:
                d.eliminated = True
                d.position = None
        elif result == CombatResult.AR:
            for a in attackers:
                self.retreating_units.append(a.id)
        elif result == CombatResult.AE:
            for a in attackers:
                a.eliminated = True
                a.position = None
        elif result == CombatResult.EX:
            # Both sides lose one unit
            if defenders:
                defenders[0].eliminated = True
                defenders[0].position = None
            if attackers:
                attackers[0].eliminated = True
                attackers[0].position = None

    def _apply_retreat(self, action: RetreatAction) -> None:
        if not self.phase.is_retreat:
            raise ValueError("Not in retreat phase")

        unit = self.registry.get(action.unit_id)
        if unit is None or not unit.is_active():
            raise ValueError(f"Invalid unit {action.unit_id}")
        if action.unit_id not in self.retreating_units:
            raise ValueError("Unit is not retreating")

        unit.position = action.destination
        self.retreating_units.remove(action.unit_id)

        if not self.retreating_units:
            self._advance_phase()
