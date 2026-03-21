"""Tests for Zone of Control."""

from strikeforce.core.hex_grid import Hex, hex_neighbors
from strikeforce.core.units import Faction, UnitType, UnitRegistry
from strikeforce.core.zoc import compute_zoc, is_in_enemy_zoc


def _make_registry_with_unit(faction: Faction, position: Hex) -> UnitRegistry:
    reg = UnitRegistry()
    reg.add_unit(faction, UnitType.INFANTRY, 1, 1, 4, position)
    return reg


class TestComputeZoc:
    def test_zoc_covers_neighbors(self):
        pos = Hex(4, 4)
        reg = _make_registry_with_unit(Faction.SOVIET, pos)
        zoc = compute_zoc(reg, Faction.SOVIET)
        for n in hex_neighbors(pos):
            assert n in zoc, f"Neighbor {n} should be in ZOC"

    def test_zoc_does_not_include_unit_hex(self):
        pos = Hex(4, 4)
        reg = _make_registry_with_unit(Faction.SOVIET, pos)
        zoc = compute_zoc(reg, Faction.SOVIET)
        # The unit's own hex is not in its ZOC set
        # (ZOC is about projecting control to adjacent hexes)
        assert pos not in zoc

    def test_eliminated_units_no_zoc(self):
        reg = UnitRegistry()
        unit = reg.add_unit(Faction.SOVIET, UnitType.INFANTRY, 1, 1, 4, Hex(4, 4))
        unit.eliminated = True
        unit.position = None
        zoc = compute_zoc(reg, Faction.SOVIET)
        assert len(zoc) == 0


class TestIsInEnemyZoc:
    def test_adjacent_to_enemy(self):
        reg = _make_registry_with_unit(Faction.SOVIET, Hex(4, 4))
        for n in hex_neighbors(Hex(4, 4)):
            assert is_in_enemy_zoc(n, Faction.US, reg)

    def test_not_adjacent(self):
        reg = _make_registry_with_unit(Faction.SOVIET, Hex(4, 4))
        assert not is_in_enemy_zoc(Hex(0, 0), Faction.US, reg)
