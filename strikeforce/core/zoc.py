"""Zone of Control computation and movement constraints."""

from __future__ import annotations

from strikeforce.core.hex_grid import Hex, hex_neighbors
from strikeforce.core.units import Faction, UnitRegistry


def compute_zoc(registry: UnitRegistry, faction: Faction) -> set[Hex]:
    """Compute all hexes in the ZOC of the given faction.

    ZOC extends to all hexes adjacent to active units of the faction.
    """
    zoc: set[Hex] = set()
    for unit in registry.active_units(faction):
        assert unit.position is not None
        for neighbor in hex_neighbors(unit.position):
            # ZOC doesn't apply to hexes occupied by friendly units
            occupant = registry.faction_at(neighbor)
            if occupant != faction:
                zoc.add(neighbor)
    return zoc


def is_in_enemy_zoc(
    h: Hex, moving_faction: Faction, registry: UnitRegistry
) -> bool:
    """Check if a hex is in the enemy's ZOC."""
    enemy_zoc = compute_zoc(registry, moving_faction.opponent)
    return h in enemy_zoc
