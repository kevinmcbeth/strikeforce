"""Combat Resolution Table and combat logic."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from strikeforce.core.units import Unit

import random


class CombatResult(Enum):
    NE = auto()   # No Effect
    DR = auto()   # Defender Retreats
    DE = auto()   # Defender Eliminated
    AR = auto()   # Attacker Retreats
    AE = auto()   # Attacker Eliminated
    EX = auto()   # Exchange (both lose one unit)


# Basic CRT: indexed by [die_roll - 1][column_index]
# Columns: 0-1 attackers, 2 attackers, 3 attackers, 4 attackers, 5 attackers, 6+ attackers
# For basic rules, column = number of attackers (capped at column count)
# For advanced/expert, column = strength difference (attack - defense), mapped to column index
_CRT = [
    # Die=1   Die=2   Die=3   Die=4   Die=5   Die=6
    # Column 0 (1 attacker / diff <= 0)
    [CombatResult.DR, CombatResult.DR, CombatResult.NE, CombatResult.AR, CombatResult.AR, CombatResult.AE],
    # Column 1 (+1 / 2 attackers)
    [CombatResult.DR, CombatResult.DR, CombatResult.DR, CombatResult.NE, CombatResult.AR, CombatResult.AR],
    # Column 2 (+2 / 3 attackers)
    [CombatResult.EX, CombatResult.DR, CombatResult.DR, CombatResult.DR, CombatResult.DR, CombatResult.NE],
    # Column 3 (+3 / 4 attackers)
    [CombatResult.DE, CombatResult.EX, CombatResult.DR, CombatResult.DR, CombatResult.DR, CombatResult.DR],
    # Column 4 (+4 / 5 attackers)
    [CombatResult.DE, CombatResult.DE, CombatResult.EX, CombatResult.DR, CombatResult.DR, CombatResult.DR],
    # Column 5 (+5 / 6+ attackers)
    [CombatResult.DE, CombatResult.DE, CombatResult.DE, CombatResult.EX, CombatResult.DR, CombatResult.DR],
]


def get_crt_column_basic(num_attackers: int) -> int:
    """Basic rules: column based on number of attacking units."""
    return min(max(num_attackers - 1, 0), 5)


def get_crt_column_advanced(attack_strength: int, defense_strength: int) -> int:
    """Advanced/Expert rules: column based on strength difference."""
    diff = attack_strength - defense_strength
    return min(max(diff, 0), 5)


def resolve_combat(column: int, die_roll: int | None = None) -> CombatResult:
    """Look up CRT result.

    Args:
        column: CRT column index (0-5).
        die_roll: 1-6, or None for random.

    Returns:
        CombatResult enum.
    """
    if die_roll is None:
        die_roll = random.randint(1, 6)
    column = min(max(column, 0), 5)
    die_roll = min(max(die_roll, 1), 6)
    return _CRT[column][die_roll - 1]


@dataclass(frozen=True, slots=True)
class CombatDeclaration:
    """A declared combat: attackers vs a target hex."""
    attacker_ids: tuple[int, ...]
    target_hex: object  # Hex

    @property
    def num_attackers(self) -> int:
        return len(self.attacker_ids)
