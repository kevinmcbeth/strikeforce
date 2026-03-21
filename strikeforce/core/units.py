"""Unit definitions and registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

from strikeforce.core.hex_grid import Hex


class Faction(Enum):
    SOVIET = auto()
    US = auto()

    @property
    def opponent(self) -> Faction:
        return Faction.US if self == Faction.SOVIET else Faction.SOVIET


class UnitType(Enum):
    INFANTRY = auto()
    ARMOR = auto()     # Expert rules
    PIONEER = auto()   # Expert rules


@dataclass(slots=True)
class Unit:
    id: int
    faction: Faction
    unit_type: UnitType
    attack: int
    defense: int
    movement: int
    position: Hex | None = None
    mp_remaining: int = 0
    disrupted: bool = False
    eliminated: bool = False

    def reset_mp(self) -> None:
        self.mp_remaining = self.movement

    def is_active(self) -> bool:
        return not self.eliminated and self.position is not None


class UnitRegistry:
    """Manages all units in the game."""

    def __init__(self) -> None:
        self._units: dict[int, Unit] = {}
        self._next_id = 0

    def add_unit(
        self,
        faction: Faction,
        unit_type: UnitType,
        attack: int,
        defense: int,
        movement: int,
        position: Hex | None = None,
    ) -> Unit:
        uid = self._next_id
        self._next_id += 1
        unit = Unit(
            id=uid,
            faction=faction,
            unit_type=unit_type,
            attack=attack,
            defense=defense,
            movement=movement,
            position=position,
            mp_remaining=movement,
        )
        self._units[uid] = unit
        return unit

    def get(self, uid: int) -> Unit | None:
        return self._units.get(uid)

    def all_units(self) -> list[Unit]:
        return list(self._units.values())

    def active_units(self, faction: Faction | None = None) -> list[Unit]:
        units = [u for u in self._units.values() if u.is_active()]
        if faction is not None:
            units = [u for u in units if u.faction == faction]
        return units

    def units_at(self, h: Hex) -> list[Unit]:
        return [u for u in self._units.values() if u.is_active() and u.position == h]

    def count_at(self, h: Hex) -> int:
        return len(self.units_at(h))

    def faction_at(self, h: Hex) -> Faction | None:
        units = self.units_at(h)
        return units[0].faction if units else None
