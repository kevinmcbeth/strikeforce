"""Scenario setup: starting positions, VP rules, turn counts."""

from __future__ import annotations

from strikeforce.core.hex_grid import Hex
from strikeforce.core.units import Faction, UnitType, UnitRegistry
from strikeforce.core.rules import RuleSet, RuleLevel


def setup_basic_units(registry: UnitRegistry) -> None:
    """Place 6 Soviet and 4 US infantry for Basic/Advanced rules."""
    # Soviet starting positions (east side)
    soviet_positions = [Hex(7, 0), Hex(8, 0), Hex(8, 1), Hex(8, 6), Hex(8, 7), Hex(7, 6)]
    for pos in soviet_positions:
        registry.add_unit(
            faction=Faction.SOVIET,
            unit_type=UnitType.INFANTRY,
            attack=1,
            defense=1,
            movement=4,
            position=pos,
        )

    # US starting positions (west side, 2 start on towns)
    us_positions = [Hex(1, 6), Hex(2, 1), Hex(3, 2), Hex(3, 4)]
    for pos in us_positions:
        registry.add_unit(
            faction=Faction.US,
            unit_type=UnitType.INFANTRY,
            attack=1,
            defense=1,
            movement=4,
            position=pos,
        )


def setup_units(registry: UnitRegistry, rules: RuleSet) -> None:
    """Set up units based on rule level."""
    if rules.level in (RuleLevel.BASIC, RuleLevel.ADVANCED):
        setup_basic_units(registry)
    else:
        # Expert setup will be expanded in Phase 5
        setup_basic_units(registry)
