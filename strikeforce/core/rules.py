"""Rule set configuration."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class RuleLevel(Enum):
    BASIC = auto()
    ADVANCED = auto()
    EXPERT = auto()


@dataclass(frozen=True, slots=True)
class RuleSet:
    level: RuleLevel
    max_stacking: int
    forest_passable: bool
    forest_mp_cost: int
    forest_defense_bonus: int
    zoc_enabled: bool
    events_enabled: bool
    use_strength_diff_crt: bool  # False = attacker count CRT, True = strength diff CRT
    max_turns: int
    units_per_side: int

    @staticmethod
    def basic() -> RuleSet:
        return RuleSet(
            level=RuleLevel.BASIC,
            max_stacking=1,
            forest_passable=False,
            forest_mp_cost=99,
            forest_defense_bonus=0,
            zoc_enabled=False,
            events_enabled=False,
            use_strength_diff_crt=False,
            max_turns=4,
            units_per_side=4,
        )

    @staticmethod
    def advanced() -> RuleSet:
        return RuleSet(
            level=RuleLevel.ADVANCED,
            max_stacking=2,
            forest_passable=True,
            forest_mp_cost=2,
            forest_defense_bonus=1,
            zoc_enabled=True,
            events_enabled=False,
            use_strength_diff_crt=True,
            max_turns=4,
            units_per_side=4,
        )

    @staticmethod
    def expert() -> RuleSet:
        return RuleSet(
            level=RuleLevel.EXPERT,
            max_stacking=2,
            forest_passable=True,
            forest_mp_cost=2,
            forest_defense_bonus=1,
            zoc_enabled=True,
            events_enabled=True,
            use_strength_diff_crt=True,
            max_turns=7,
            units_per_side=10,
        )
