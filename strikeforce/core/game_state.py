"""Game state and phase definitions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from strikeforce.core.hex_grid import Hex
from strikeforce.core.units import Faction


class GamePhase(Enum):
    # Soviet phases
    SOVIET_EVENT = auto()
    SOVIET_MOVEMENT = auto()
    SOVIET_COMBAT_DECLARE = auto()
    SOVIET_COMBAT_RESOLVE = auto()
    SOVIET_RETREAT = auto()
    # US phases
    US_EVENT = auto()
    US_MOVEMENT = auto()
    US_COMBAT_DECLARE = auto()
    US_COMBAT_RESOLVE = auto()
    US_RETREAT = auto()
    # Terminal
    GAME_OVER = auto()

    @property
    def faction(self) -> Faction | None:
        if self == GamePhase.GAME_OVER:
            return None
        return Faction.SOVIET if self.name.startswith("SOVIET") else Faction.US

    @property
    def is_movement(self) -> bool:
        return self in (GamePhase.SOVIET_MOVEMENT, GamePhase.US_MOVEMENT)

    @property
    def is_combat_declare(self) -> bool:
        return self in (GamePhase.SOVIET_COMBAT_DECLARE, GamePhase.US_COMBAT_DECLARE)

    @property
    def is_combat_resolve(self) -> bool:
        return self in (GamePhase.SOVIET_COMBAT_RESOLVE, GamePhase.US_COMBAT_RESOLVE)

    @property
    def is_retreat(self) -> bool:
        return self in (GamePhase.SOVIET_RETREAT, GamePhase.US_RETREAT)

    @property
    def is_event(self) -> bool:
        return self in (GamePhase.SOVIET_EVENT, GamePhase.US_EVENT)


# Phase order for turn cycling
SOVIET_PHASES = [
    GamePhase.SOVIET_EVENT,
    GamePhase.SOVIET_MOVEMENT,
    GamePhase.SOVIET_COMBAT_DECLARE,
    GamePhase.SOVIET_COMBAT_RESOLVE,
    GamePhase.SOVIET_RETREAT,
]

US_PHASES = [
    GamePhase.US_EVENT,
    GamePhase.US_MOVEMENT,
    GamePhase.US_COMBAT_DECLARE,
    GamePhase.US_COMBAT_RESOLVE,
    GamePhase.US_RETREAT,
]

TURN_PHASES = SOVIET_PHASES + US_PHASES


@dataclass(frozen=True, slots=True)
class Action:
    """Base for all game actions."""
    pass


@dataclass(frozen=True, slots=True)
class MoveAction(Action):
    """Move one unit one hex."""
    unit_id: int
    destination: Hex


@dataclass(frozen=True, slots=True)
class CombatDeclareAction(Action):
    """Declare attackers against a target hex."""
    attacker_ids: tuple[int, ...]
    target_hex: Hex


@dataclass(frozen=True, slots=True)
class RetreatAction(Action):
    """Retreat one unit to an adjacent hex."""
    unit_id: int
    destination: Hex


@dataclass(frozen=True, slots=True)
class PassAction(Action):
    """End current sub-phase."""
    pass


@dataclass(frozen=True, slots=True)
class EventChoiceAction(Action):
    """Select an event option (Expert rules)."""
    choice: int
