"""Tests for combat resolution."""

from strikeforce.core.combat import (
    CombatResult,
    get_crt_column_basic,
    get_crt_column_advanced,
    resolve_combat,
)


class TestCRTColumnBasic:
    def test_one_attacker(self):
        assert get_crt_column_basic(1) == 0

    def test_three_attackers(self):
        assert get_crt_column_basic(3) == 2

    def test_capped_at_five(self):
        assert get_crt_column_basic(10) == 5


class TestCRTColumnAdvanced:
    def test_equal_strength(self):
        assert get_crt_column_advanced(2, 2) == 0

    def test_attacker_advantage(self):
        assert get_crt_column_advanced(4, 1) == 3

    def test_defender_advantage(self):
        assert get_crt_column_advanced(1, 3) == 0  # Clamped to 0

    def test_capped(self):
        assert get_crt_column_advanced(10, 1) == 5


class TestResolveCombat:
    def test_deterministic_rolls(self):
        # Column 0, die 1 = DR
        assert resolve_combat(0, die_roll=1) == CombatResult.DR
        # Column 0, die 4 = AR
        assert resolve_combat(0, die_roll=4) == CombatResult.AR
        # Column 0, die 6 = AE
        assert resolve_combat(0, die_roll=6) == CombatResult.AE

    def test_high_column_favors_attacker(self):
        # Column 5, die 1 = DE
        assert resolve_combat(5, die_roll=1) == CombatResult.DE
        # Column 5, die 2 = DE
        assert resolve_combat(5, die_roll=2) == CombatResult.DE

    def test_column_clamp(self):
        # Should not crash with out-of-range values
        resolve_combat(-1, die_roll=3)
        resolve_combat(10, die_roll=3)

    def test_random_roll_returns_valid(self):
        for col in range(6):
            result = resolve_combat(col)
            assert isinstance(result, CombatResult)
