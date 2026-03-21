"""Expert random events system (stub for Phase 5)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class EventType(Enum):
    AIR_SUPPORT = auto()       # +2 attack to one combat
    ARTILLERY = auto()         # +1 attack to one combat
    SPETSNAZ = auto()          # Roll twice, use lower
    REINFORCEMENTS = auto()    # Add one unit
    REPLACEMENTS = auto()      # Restore one eliminated unit
    COMMAND_PROBLEMS = auto()  # Lose one unit's movement


@dataclass(frozen=True, slots=True)
class Event:
    event_type: EventType
    faction_name: str
    description: str
