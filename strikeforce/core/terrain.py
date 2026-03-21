"""Terrain types and game map definition."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from strikeforce.core.hex_grid import Hex, COLS, ROWS, all_hexes


class TerrainType(Enum):
    CLEAR = auto()
    FOREST = auto()
    TOWN = auto()


@dataclass(frozen=True, slots=True)
class TerrainHex:
    terrain: TerrainType
    name: str | None = None  # For towns


class GameMap:
    """Immutable hex map with terrain data."""

    def __init__(self, terrain: dict[Hex, TerrainHex]):
        self._terrain = dict(terrain)

    def __getitem__(self, h: Hex) -> TerrainHex:
        return self._terrain.get(h, TerrainHex(TerrainType.CLEAR))

    def terrain_at(self, h: Hex) -> TerrainType:
        return self[h].terrain

    def towns(self) -> list[Hex]:
        return [h for h, t in self._terrain.items() if t.terrain == TerrainType.TOWN]

    def forests(self) -> list[Hex]:
        return [h for h, t in self._terrain.items() if t.terrain == TerrainType.FOREST]

    @staticmethod
    def standard_map() -> GameMap:
        """Create the standard Strike Force One map."""
        terrain: dict[Hex, TerrainHex] = {}

        # Forest hexes
        for h in [Hex(2, 6), Hex(3, 7), Hex(3, 3), Hex(5, 6), Hex(6, 3)]:
            terrain[h] = TerrainHex(TerrainType.FOREST)

        # Town hexes
        terrain[Hex(1, 7)] = TerrainHex(TerrainType.TOWN, "Bergtheim")
        terrain[Hex(3, 2)] = TerrainHex(TerrainType.TOWN, "Ganheim")
        terrain[Hex(4, 5)] = TerrainHex(TerrainType.TOWN, "Essleben")

        return GameMap(terrain)
