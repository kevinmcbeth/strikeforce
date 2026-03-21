"""Tests for hex grid coordinate system."""

from strikeforce.core.hex_grid import Hex, Cube, hex_distance, hex_neighbors, all_hexes, reachable_hexes


class TestHexCubeConversion:
    def test_roundtrip_origin(self):
        h = Hex(0, 0)
        assert h.to_cube().to_hex() == h

    def test_roundtrip_all_hexes(self):
        for h in all_hexes():
            assert h.to_cube().to_hex() == h, f"Failed roundtrip for {h}"

    def test_cube_values(self):
        # Hex(0,0) should give cube (0,0,0)
        c = Hex(0, 0).to_cube()
        assert c.q == 0 and c.r == 0 and c.s == 0

    def test_cube_constraint(self):
        for h in all_hexes():
            c = h.to_cube()
            assert c.q + c.r + c.s == 0, f"Cube constraint violated for {h}"


class TestHexDistance:
    def test_same_hex(self):
        assert hex_distance(Hex(3, 3), Hex(3, 3)) == 0

    def test_adjacent(self):
        h = Hex(4, 4)
        for n in hex_neighbors(h):
            assert hex_distance(h, n) == 1, f"Distance to neighbor {n} should be 1"

    def test_two_apart(self):
        # Moving two hexes in one direction
        assert hex_distance(Hex(0, 0), Hex(2, 0)) == 2


class TestHexNeighbors:
    def test_center_has_six_neighbors(self):
        n = hex_neighbors(Hex(4, 4))
        assert len(n) == 6

    def test_corner_has_fewer(self):
        n = hex_neighbors(Hex(0, 0))
        assert len(n) < 6

    def test_all_neighbors_in_bounds(self):
        for h in all_hexes():
            for n in hex_neighbors(h):
                assert n.in_bounds(), f"Neighbor {n} of {h} out of bounds"

    def test_neighbors_are_adjacent(self):
        for h in all_hexes():
            for n in hex_neighbors(h):
                assert hex_distance(h, n) == 1


class TestInBounds:
    def test_valid(self):
        assert Hex(0, 0).in_bounds()
        assert Hex(8, 7).in_bounds()
        assert Hex(4, 4).in_bounds()

    def test_invalid(self):
        assert not Hex(-1, 0).in_bounds()
        assert not Hex(0, -1).in_bounds()
        assert not Hex(9, 0).in_bounds()
        assert not Hex(0, 8).in_bounds()


class TestAllHexes:
    def test_count(self):
        hexes = list(all_hexes())
        assert len(hexes) == 68  # 5 even cols × 8 + 4 odd cols × 7


class TestReachableHexes:
    def test_flat_terrain(self):
        """On flat terrain with 4 MP, should reach many hexes."""
        start = Hex(4, 4)
        reachable = reachable_hexes(
            start, 4, cost_fn=lambda a, b: 1, blocked_fn=None
        )
        assert len(reachable) > 0
        # All reachable hexes should be within distance 4
        for h, cost in reachable.items():
            assert cost <= 4
            assert hex_distance(start, h) <= cost

    def test_blocked_hex(self):
        """Blocked hexes should not be reachable."""
        blocked = Hex(4, 5)
        start = Hex(4, 4)
        reachable = reachable_hexes(
            start, 4,
            cost_fn=lambda a, b: 1,
            blocked_fn=lambda h: h == blocked,
        )
        assert blocked not in reachable

    def test_zero_mp(self):
        reachable = reachable_hexes(
            Hex(4, 4), 0, cost_fn=lambda a, b: 1
        )
        assert len(reachable) == 0

    def test_start_not_in_results(self):
        reachable = reachable_hexes(
            Hex(4, 4), 4, cost_fn=lambda a, b: 1
        )
        assert Hex(4, 4) not in reachable
