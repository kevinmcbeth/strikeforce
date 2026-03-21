"""Hex grid coordinate system and pathfinding.

Uses offset coordinates (col 0-8, row 0-7) for storage.
Converts to cube coordinates for distance and neighbor calculations.
Odd columns are shifted down (odd-q offset layout).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

COLS = 9
ROWS = 8


@dataclass(frozen=True, slots=True)
class Hex:
    """Offset coordinate on the game board."""

    col: int
    row: int

    def in_bounds(self) -> bool:
        if not (0 <= self.col < COLS):
            return False
        max_row = ROWS - 1 if self.col % 2 == 0 else ROWS - 2
        return 0 <= self.row <= max_row

    def to_cube(self) -> Cube:
        q = self.col
        r = self.row - (self.col - (self.col & 1)) // 2
        s = -q - r
        return Cube(q, r, s)

    def __repr__(self) -> str:
        return f"Hex({self.col},{self.row})"


@dataclass(frozen=True, slots=True)
class Cube:
    """Cube coordinate for hex math."""

    q: int
    r: int
    s: int

    def to_hex(self) -> Hex:
        col = self.q
        row = self.r + (self.q - (self.q & 1)) // 2
        return Hex(col, row)

    def distance(self, other: Cube) -> int:
        return max(abs(self.q - other.q), abs(self.r - other.r), abs(self.s - other.s))


# The six cube-coordinate direction vectors
_CUBE_DIRECTIONS = [
    Cube(+1, 0, -1),
    Cube(+1, -1, 0),
    Cube(0, -1, +1),
    Cube(-1, 0, +1),
    Cube(-1, +1, 0),
    Cube(0, +1, -1),
]


def hex_distance(a: Hex, b: Hex) -> int:
    return a.to_cube().distance(b.to_cube())


def hex_neighbors(h: Hex) -> list[Hex]:
    """Return all in-bounds neighbors of a hex."""
    cube = h.to_cube()
    result = []
    for d in _CUBE_DIRECTIONS:
        neighbor = Cube(cube.q + d.q, cube.r + d.r, cube.s + d.s).to_hex()
        if neighbor.in_bounds():
            result.append(neighbor)
    return result


def max_row(col: int) -> int:
    """Maximum row index for a given column (odd columns are shorter)."""
    return ROWS - 1 if col % 2 == 0 else ROWS - 2


def all_hexes() -> Iterator[Hex]:
    """Iterate over every hex on the board."""
    for col in range(COLS):
        for row in range(max_row(col) + 1):
            yield Hex(col, row)


def reachable_hexes(
    start: Hex,
    movement_points: int,
    cost_fn: callable,
    blocked_fn: callable | None = None,
    zoc_halt_fn: callable | None = None,
) -> dict[Hex, int]:
    """Dijkstra-based reachable hex computation.

    Args:
        start: Starting hex.
        movement_points: Total MPs available.
        cost_fn: (from_hex, to_hex) -> int movement cost, or None if impassable.
        blocked_fn: (hex) -> bool, True if hex cannot be entered at all.
        zoc_halt_fn: (hex) -> bool, True if entering this hex costs all remaining MP.

    Returns:
        Dict mapping reachable Hex -> MP cost to reach it (excluding start).
    """
    import heapq

    dist: dict[Hex, int] = {start: 0}
    # Track whether we stopped due to ZOC (can't move further from that hex)
    zoc_stopped: set[Hex] = set()
    heap = [(0, start.col, start.row)]  # cost, col, row for tiebreaking

    while heap:
        cost, c, r = heapq.heappop(heap)
        current = Hex(c, r)
        if cost > dist.get(current, float("inf")):
            continue
        if current in zoc_stopped:
            continue

        for neighbor in hex_neighbors(current):
            if blocked_fn and blocked_fn(neighbor):
                continue

            step_cost = cost_fn(current, neighbor)
            if step_cost is None:
                continue

            new_cost = cost + step_cost

            # ZOC halt: entering enemy ZOC uses all remaining MP
            if zoc_halt_fn and zoc_halt_fn(neighbor) and neighbor != start:
                new_cost = movement_points

            if new_cost > movement_points:
                continue
            if new_cost < dist.get(neighbor, float("inf")):
                dist[neighbor] = new_cost
                if zoc_halt_fn and zoc_halt_fn(neighbor):
                    zoc_stopped.add(neighbor)
                heapq.heappush(heap, (new_cost, neighbor.col, neighbor.row))

    # Remove start from results
    dist.pop(start, None)
    return dist
