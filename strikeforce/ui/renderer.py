"""Hex grid renderer using Pygame – polished strategy-game aesthetic."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

import pygame

from strikeforce.core.hex_grid import Hex, COLS, ROWS, all_hexes
from strikeforce.core.terrain import TerrainType
from strikeforce.core.units import Faction, Unit, UnitType
from strikeforce.core.game_state import MoveAction, CombatDeclareAction, RetreatAction

if TYPE_CHECKING:
    from strikeforce.core.game_engine import GameEngine

# ── Palette ──────────────────────────────────────────────────────────────────
# Natural / muted tones
COL_BG = (28, 32, 38)

# Terrain fills – base colors (procedural variation added at draw time)
COL_CLEAR_BASE = (138, 156, 112)
COL_FOREST_BASE = (52, 78, 44)
COL_TOWN_BASE = (164, 148, 118)

# Hex grid lines – very subtle
COL_GRID = (0, 0, 0, 45)

# Factions – muted military palette
COL_SOVIET_BG = (165, 48, 48)
COL_SOVIET_FG = (240, 220, 210)
COL_US_BG = (48, 88, 148)
COL_US_FG = (220, 230, 245)

# Selection / interaction
COL_SELECTED_GLOW = (255, 230, 80)
COL_COMBAT_LINE = (255, 140, 30)
COL_COMBAT_TARGET = (255, 100, 40)

# HUD
COL_HUD_BG = (22, 24, 30)
COL_HUD_BORDER = (55, 58, 68)
COL_HUD_TEXT = (210, 210, 210)
COL_HUD_DIM = (130, 130, 135)
COL_HUD_ACCENT = (200, 180, 130)

HUD_HEIGHT = 100


def _seed_for_hex(h: Hex) -> int:
    """Deterministic seed per hex for procedural variation."""
    return hash((h.col, h.row, 42))


class HexRenderer:
    """Renders the hex grid, units, and HUD with polished game graphics."""

    def __init__(self, screen_width: int, screen_height: int) -> None:
        self.screen_w = screen_width
        self.screen_h = screen_height
        self.board_h = screen_height - HUD_HEIGHT

        margin = 20
        size_by_width = (screen_width - 2 * margin) / (1.5 * COLS + 0.5)
        size_by_height = (self.board_h - 2 * margin) / ((ROWS + 0.5) * math.sqrt(3))
        self.hex_size = min(size_by_width, size_by_height)

        grid_w = (1.5 * COLS + 0.5) * self.hex_size
        grid_h = (ROWS + 0.5) * math.sqrt(3) * self.hex_size
        self.offset_x = (screen_width - grid_w) / 2 + self.hex_size
        self.offset_y = (self.board_h - grid_h) / 2 + math.sqrt(3) / 2 * self.hex_size

        self.font: pygame.font.Font | None = None
        self.small_font: pygame.font.Font | None = None
        self.big_font: pygame.font.Font | None = None
        self.symbol_font: pygame.font.Font | None = None

        # Pre-baked terrain surfaces (generated once after fonts init)
        self._terrain_cache: dict[tuple[int, int], pygame.Surface] = {}

    def init_fonts(self) -> None:
        self.font = pygame.font.SysFont("monospace", max(12, int(self.hex_size * 0.35)))
        self.small_font = pygame.font.SysFont("monospace", max(10, int(self.hex_size * 0.25)))
        self.big_font = pygame.font.SysFont("monospace", max(16, int(self.hex_size * 0.5)))
        self.symbol_font = pygame.font.SysFont("monospace", max(10, int(self.hex_size * 0.22)))
        self._prebake_terrain()

    # ── Coordinate conversion ────────────────────────────────────────────────

    def hex_to_pixel(self, h: Hex) -> tuple[float, float]:
        x = self.offset_x + h.col * 1.5 * self.hex_size
        y = self.offset_y + h.row * math.sqrt(3) * self.hex_size
        if h.col & 1:
            y += math.sqrt(3) / 2 * self.hex_size
        return x, y

    def pixel_to_hex(self, px: float, py: float) -> Hex | None:
        best = None
        best_dist = float("inf")
        for h in all_hexes():
            cx, cy = self.hex_to_pixel(h)
            d = (px - cx) ** 2 + (py - cy) ** 2
            if d < best_dist:
                best_dist = d
                best = h
        if best and best_dist < (self.hex_size * 1.1) ** 2:
            return best
        return None

    def _hex_corners(self, cx: float, cy: float) -> list[tuple[float, float]]:
        corners = []
        for i in range(6):
            angle = math.radians(60 * i)
            corners.append((
                cx + self.hex_size * math.cos(angle),
                cy + self.hex_size * math.sin(angle),
            ))
        return corners

    # ── Terrain pre-bake ─────────────────────────────────────────────────────

    def _prebake_terrain(self) -> None:
        """Generate one surface per hex with procedural terrain detail."""
        sz = int(self.hex_size * 2.4)
        half = sz // 2
        for h in all_hexes():
            surf = pygame.Surface((sz, sz), pygame.SRCALPHA)
            rng = random.Random(_seed_for_hex(h))
            self._paint_terrain(surf, half, half, h, rng)
            self._terrain_cache[(h.col, h.row)] = surf

    def _paint_terrain(
        self,
        surf: pygame.Surface,
        cx: int,
        cy: int,
        h: Hex,
        rng: random.Random,
    ) -> None:
        """Paint procedural terrain detail on *surf* centred at (cx, cy).

        This is called once per hex at init and cached.  All geometry is
        relative to the local surface.
        """
        # We don't know terrain at init time, so we'll draw at render time
        # Instead, cache the RNG state for consistent procedural detail
        pass  # terrain drawn live since it depends on engine state

    # ── Main draw ────────────────────────────────────────────────────────────

    def draw(
        self,
        surface: pygame.Surface,
        engine: GameEngine,
        selected_unit: Unit | None = None,
        highlighted_hexes: dict[Hex, str] | None = None,
        pending_attackers: set[int] | None = None,
        pending_target: Hex | None = None,
    ) -> None:
        surface.fill(COL_BG)
        self._draw_board(surface, engine, selected_unit, highlighted_hexes,
                         pending_attackers, pending_target)
        self._draw_hud(surface, engine, selected_unit)

    # ── Board ────────────────────────────────────────────────────────────────

    def _draw_board(
        self,
        surface: pygame.Surface,
        engine: GameEngine,
        selected_unit: Unit | None,
        highlighted_hexes: dict[Hex, str] | None,
        pending_attackers: set[int] | None,
        pending_target: Hex | None,
    ) -> None:
        highlighted_hexes = highlighted_hexes or {}
        pending_attackers = pending_attackers or set()

        for h in all_hexes():
            cx, cy = self.hex_to_pixel(h)
            corners = self._hex_corners(cx, cy)
            terrain = engine.game_map.terrain_at(h)

            # --- Terrain fill with procedural variation ---
            self._draw_terrain_hex(surface, cx, cy, corners, h, terrain)

            # --- Highlight overlay (feathered) ---
            if h in highlighted_hexes:
                self._draw_highlight(surface, cx, cy, corners, highlighted_hexes[h])

            # --- Pending combat target ring ---
            if h == pending_target:
                self._draw_target_ring(surface, cx, cy)

            # --- Subtle grid border ---
            border_surf = pygame.Surface(
                (int(self.hex_size * 2.4), int(self.hex_size * 2.4)), pygame.SRCALPHA
            )
            bsz = int(self.hex_size * 2.4)
            bhalf = bsz // 2
            local = [(x - cx + bhalf, y - cy + bhalf) for x, y in corners]
            pygame.draw.polygon(border_surf, COL_GRID, local, 1)
            surface.blit(border_surf, (cx - bhalf, cy - bhalf))

            # --- Town name (no coordinate labels) ---
            if terrain == TerrainType.TOWN and self.small_font:
                th = engine.game_map[h]
                if th.name:
                    name_surf = self.small_font.render(th.name, True, (60, 50, 40))
                    surface.blit(name_surf, (cx - name_surf.get_width() // 2,
                                             cy + self.hex_size * 0.50))

        # --- Units ---
        for unit in engine.registry.all_units():
            if not unit.is_active():
                continue
            self._draw_unit(surface, unit, engine, selected_unit, pending_attackers)

        # --- Combat lines (dashed) ---
        for combat in engine.pending_combats:
            tx, ty = self.hex_to_pixel(combat.target_hex)
            for aid in combat.attacker_ids:
                attacker = engine.registry.get(aid)
                if attacker and attacker.position:
                    ax, ay = self.hex_to_pixel(attacker.position)
                    self._draw_dashed_line(surface, (ax, ay), (tx, ty),
                                           COL_COMBAT_LINE, 2, 8, 5)

    # ── Terrain rendering ────────────────────────────────────────────────────

    def _draw_terrain_hex(
        self,
        surface: pygame.Surface,
        cx: float,
        cy: float,
        corners: list[tuple[float, float]],
        h: Hex,
        terrain: TerrainType,
    ) -> None:
        """Draw a single hex with procedural terrain detail."""
        rng = random.Random(_seed_for_hex(h))

        if terrain == TerrainType.CLEAR:
            self._draw_clear_hex(surface, cx, cy, corners, rng)
        elif terrain == TerrainType.FOREST:
            self._draw_forest_hex(surface, cx, cy, corners, rng)
        elif terrain == TerrainType.TOWN:
            self._draw_town_hex(surface, cx, cy, corners, rng)

    def _vary_color(self, base: tuple[int, int, int], rng: random.Random,
                    spread: int = 12) -> tuple[int, int, int]:
        return tuple(  # type: ignore[return-value]
            max(0, min(255, c + rng.randint(-spread, spread))) for c in base
        )

    def _draw_clear_hex(self, surface: pygame.Surface, cx: float, cy: float,
                        corners: list, rng: random.Random) -> None:
        # Base fill with slight per-hex colour shift
        fill = self._vary_color(COL_CLEAR_BASE, rng, 10)
        pygame.draw.polygon(surface, fill, corners)

        # Scatter small dots / tufts for grass texture
        s = self.hex_size
        for _ in range(int(s * 0.6)):
            dx = rng.uniform(-s * 0.7, s * 0.7)
            dy = rng.uniform(-s * 0.6, s * 0.6)
            px, py = cx + dx, cy + dy
            if self._point_in_hex(px, py, cx, cy):
                shade = rng.randint(-18, 8)
                c = (fill[0] + shade, fill[1] + shade - 4, fill[2] + shade + 2)
                c = tuple(max(0, min(255, v)) for v in c)
                r = rng.choice([1, 1, 2])
                pygame.draw.circle(surface, c, (int(px), int(py)), r)

    def _draw_forest_hex(self, surface: pygame.Surface, cx: float, cy: float,
                         corners: list, rng: random.Random) -> None:
        # Dark green base
        fill = self._vary_color(COL_FOREST_BASE, rng, 8)
        pygame.draw.polygon(surface, fill, corners)

        # Draw small procedural tree shapes
        s = self.hex_size
        n_trees = rng.randint(4, 7)
        for _ in range(n_trees):
            dx = rng.uniform(-s * 0.55, s * 0.55)
            dy = rng.uniform(-s * 0.45, s * 0.45)
            tx, ty = cx + dx, cy + dy
            if not self._point_in_hex(tx, ty, cx, cy):
                continue
            tree_h = rng.uniform(s * 0.18, s * 0.30)
            trunk_w = max(1, int(tree_h * 0.15))
            # Trunk
            pygame.draw.line(surface, (60, 45, 30),
                             (int(tx), int(ty)),
                             (int(tx), int(ty - tree_h * 0.4)),
                             trunk_w)
            # Canopy – triangular
            shade = rng.randint(-15, 15)
            canopy_col = (
                max(0, min(255, 38 + shade)),
                max(0, min(255, 72 + shade)),
                max(0, min(255, 34 + shade)),
            )
            top = (int(tx), int(ty - tree_h))
            bl = (int(tx - tree_h * 0.35), int(ty - tree_h * 0.2))
            br = (int(tx + tree_h * 0.35), int(ty - tree_h * 0.2))
            pygame.draw.polygon(surface, canopy_col, [top, bl, br])

    def _draw_town_hex(self, surface: pygame.Surface, cx: float, cy: float,
                       corners: list, rng: random.Random) -> None:
        # Warm earth base
        fill = self._vary_color(COL_TOWN_BASE, rng, 8)
        pygame.draw.polygon(surface, fill, corners)

        # Draw small building rooftops
        s = self.hex_size
        n_buildings = rng.randint(3, 5)
        for _ in range(n_buildings):
            dx = rng.uniform(-s * 0.45, s * 0.45)
            dy = rng.uniform(-s * 0.35, s * 0.35)
            bx, by = cx + dx, cy + dy
            if not self._point_in_hex(bx, by, cx, cy):
                continue
            bw = rng.uniform(s * 0.12, s * 0.22)
            bh = rng.uniform(s * 0.10, s * 0.18)
            shade = rng.randint(-20, 10)
            roof_col = (
                max(0, min(255, 140 + shade)),
                max(0, min(255, 115 + shade)),
                max(0, min(255, 85 + shade)),
            )
            rect = pygame.Rect(int(bx - bw / 2), int(by - bh / 2),
                               int(bw), int(bh))
            pygame.draw.rect(surface, roof_col, rect)
            # Darker roof outline
            pygame.draw.rect(surface, (roof_col[0] - 30, roof_col[1] - 30,
                                       roof_col[2] - 30), rect, 1)

    def _point_in_hex(self, px: float, py: float, cx: float, cy: float) -> bool:
        """Quick check if point is inside the hex (approximate)."""
        dx = abs(px - cx)
        dy = abs(py - cy)
        s = self.hex_size * 0.85  # shrink slightly to keep details inside
        h = s * math.sqrt(3) / 2
        if dx > s or dy > h:
            return False
        return dy <= h - (h / (s * 0.5)) * max(0, dx - s * 0.5)

    # ── Highlight overlay ────────────────────────────────────────────────────

    def _draw_highlight(self, surface: pygame.Surface, cx: float, cy: float,
                        corners: list, kind: str) -> None:
        sz = int(self.hex_size * 2.4)
        half = sz // 2
        overlay = pygame.Surface((sz, sz), pygame.SRCALPHA)
        if kind == "move":
            col = (80, 220, 80, 55)
        elif kind == "attack":
            col = (220, 60, 60, 55)
        elif kind == "retreat":
            col = (220, 180, 50, 55)
        else:
            col = (180, 180, 180, 40)
        local = [(x - cx + half, y - cy + half) for x, y in corners]
        pygame.draw.polygon(overlay, col, local)
        # Feathered border ring for softer look
        border_col = (col[0], col[1], col[2], col[3] + 30)
        pygame.draw.polygon(overlay, border_col, local, 2)
        surface.blit(overlay, (cx - half, cy - half))

    # ── Selection glow ───────────────────────────────────────────────────────

    def _draw_selection_glow(self, surface: pygame.Surface, cx: int, cy: int,
                             w: int, h: int) -> None:
        """Draw a soft glow ring around a unit rectangle."""
        for i in range(4, 0, -1):
            alpha = 40 + (4 - i) * 30
            col = (COL_SELECTED_GLOW[0], COL_SELECTED_GLOW[1],
                   COL_SELECTED_GLOW[2], alpha)
            glow_rect = pygame.Rect(cx - w // 2 - i, cy - h // 2 - i,
                                    w + 2 * i, h + 2 * i)
            glow_surf = pygame.Surface((glow_rect.w, glow_rect.h), pygame.SRCALPHA)
            pygame.draw.rect(glow_surf, col, (0, 0, glow_rect.w, glow_rect.h), 2)
            surface.blit(glow_surf, glow_rect.topleft)

    def _draw_pending_glow(self, surface: pygame.Surface, cx: int, cy: int,
                           w: int, h: int) -> None:
        for i in range(3, 0, -1):
            alpha = 50 + (3 - i) * 30
            col = (COL_COMBAT_LINE[0], COL_COMBAT_LINE[1],
                   COL_COMBAT_LINE[2], alpha)
            glow_rect = pygame.Rect(cx - w // 2 - i, cy - h // 2 - i,
                                    w + 2 * i, h + 2 * i)
            glow_surf = pygame.Surface((glow_rect.w, glow_rect.h), pygame.SRCALPHA)
            pygame.draw.rect(glow_surf, col, (0, 0, glow_rect.w, glow_rect.h), 2)
            surface.blit(glow_surf, glow_rect.topleft)

    # ── Target ring ──────────────────────────────────────────────────────────

    def _draw_target_ring(self, surface: pygame.Surface, cx: float, cy: float) -> None:
        r = int(self.hex_size * 0.75)
        for i in range(3):
            alpha = 120 - i * 35
            col = (COL_COMBAT_TARGET[0], COL_COMBAT_TARGET[1],
                   COL_COMBAT_TARGET[2], alpha)
            ring_surf = pygame.Surface((r * 2 + 6, r * 2 + 6), pygame.SRCALPHA)
            pygame.draw.circle(ring_surf, col,
                               (r + 3, r + 3), r + i, 2)
            surface.blit(ring_surf, (int(cx) - r - 3, int(cy) - r - 3))

    # ── Dashed line ──────────────────────────────────────────────────────────

    @staticmethod
    def _draw_dashed_line(surface: pygame.Surface,
                          start: tuple[float, float],
                          end: tuple[float, float],
                          color: tuple, width: int = 2,
                          dash_len: int = 8, gap_len: int = 5) -> None:
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        dist = math.hypot(dx, dy)
        if dist < 1:
            return
        ux, uy = dx / dist, dy / dist
        drawn = 0.0
        while drawn < dist:
            seg_end = min(drawn + dash_len, dist)
            sx = start[0] + ux * drawn
            sy = start[1] + uy * drawn
            ex = start[0] + ux * seg_end
            ey = start[1] + uy * seg_end
            pygame.draw.line(surface, color,
                             (int(sx), int(sy)), (int(ex), int(ey)), width)
            drawn += dash_len + gap_len

    # ── Unit rendering ───────────────────────────────────────────────────────

    _NATO_SYMBOLS: dict[UnitType, str] = {
        UnitType.INFANTRY: "X",    # infantry cross
        UnitType.ARMOR: "<>",      # armor diamond
        UnitType.PIONEER: "E",     # engineer
    }

    def _draw_unit(
        self,
        surface: pygame.Surface,
        unit: Unit,
        engine: GameEngine,
        selected_unit: Unit | None,
        pending_attackers: set[int],
    ) -> None:
        cx, cy = self.hex_to_pixel(unit.position)

        # Stack offset for multiple units at same hex
        same_hex = engine.registry.units_at(unit.position)
        if len(same_hex) > 1:
            idx = same_hex.index(unit)
            cy += (idx - (len(same_hex) - 1) / 2) * self.hex_size * 0.35

        # Unit rectangle dimensions
        uw = int(self.hex_size * 0.65)
        uh = int(self.hex_size * 0.42)
        ucx, ucy = int(cx), int(cy)

        # Faction colours
        if unit.faction == Faction.SOVIET:
            bg = COL_SOVIET_BG
            fg = COL_SOVIET_FG
        else:
            bg = COL_US_BG
            fg = COL_US_FG

        is_selected = selected_unit and unit.id == selected_unit.id
        is_pending = unit.id in pending_attackers

        # Glow effects
        if is_selected:
            self._draw_selection_glow(surface, ucx, ucy, uw, uh)
        elif is_pending:
            self._draw_pending_glow(surface, ucx, ucy, uw, uh)

        # Main rectangle
        rect = pygame.Rect(ucx - uw // 2, ucy - uh // 2, uw, uh)
        pygame.draw.rect(surface, bg, rect)
        # Darker border
        darker = tuple(max(0, c - 40) for c in bg)
        pygame.draw.rect(surface, darker, rect, 1)

        # NATO symbol (top portion)
        if self.symbol_font:
            sym = self._NATO_SYMBOLS.get(unit.unit_type, "?")
            sym_surf = self.symbol_font.render(sym, True, fg)
            surface.blit(sym_surf, (ucx - sym_surf.get_width() // 2,
                                    ucy - uh // 2 + 1))

        # Attack / Defense (bottom portion)
        if self.small_font:
            stat_label = f"{unit.attack}-{unit.defense}"
            stat_surf = self.small_font.render(stat_label, True, fg)
            surface.blit(stat_surf, (ucx - stat_surf.get_width() // 2,
                                     ucy + uh // 2 - stat_surf.get_height() - 1))

        # MP indicator during movement phase
        if self.small_font and engine.phase.is_movement:
            mp_col = fg if unit.mp_remaining > 0 else (160, 140, 140)
            mp_surf = self.small_font.render(str(unit.mp_remaining), True, mp_col)
            surface.blit(mp_surf, (ucx - mp_surf.get_width() // 2,
                                   ucy + uh // 2 + 2))

    # ── HUD ──────────────────────────────────────────────────────────────────

    def _draw_hud(
        self,
        surface: pygame.Surface,
        engine: GameEngine,
        selected_unit: Unit | None,
    ) -> None:
        hud_y = self.board_h
        pygame.draw.rect(surface, COL_HUD_BG, (0, hud_y, self.screen_w, HUD_HEIGHT))
        # Top separator – subtle double line
        pygame.draw.line(surface, COL_HUD_BORDER, (0, hud_y), (self.screen_w, hud_y), 1)
        pygame.draw.line(surface, (40, 42, 50), (0, hud_y + 2), (self.screen_w, hud_y + 2), 1)

        if not self.font or not self.big_font:
            return

        x = 18
        y = hud_y + 10

        # ── Turn / phase indicator ──
        faction_name = engine.phase.faction.name if engine.phase.faction else "---"
        phase_label = engine.phase.name.replace("SOVIET_", "").replace("US_", "")
        if engine.game_over:
            if engine.winner:
                turn_text = f"GAME OVER  —  {engine.winner.name} WINS"
            else:
                turn_text = "GAME OVER  —  DRAW"
            text_col = COL_HUD_ACCENT
        else:
            turn_text = f"TURN {engine.turn}/{engine.rules.max_turns}"
            text_col = COL_HUD_ACCENT

        # Large turn text
        text_surf = self.big_font.render(turn_text, True, text_col)
        surface.blit(text_surf, (x, y))

        # Faction + phase to the right of turn indicator
        if not engine.game_over:
            fp_text = f"{faction_name}  ·  {phase_label}"
            fp_surf = self.font.render(fp_text, True, COL_HUD_DIM)
            surface.blit(fp_surf, (x + text_surf.get_width() + 20, y + 4))

        # ── Instructions ──
        y += 28
        if engine.phase.is_movement:
            instr = "Select unit → click hex to move · SPACE to end movement"
        elif engine.phase.is_combat_declare:
            instr = "Select attacker → click enemy to declare · SPACE to resolve"
        elif engine.phase.is_retreat:
            instr = "Click hex to retreat the unit"
        elif engine.game_over:
            instr = "N — new game   Q — quit"
        else:
            instr = ""
        instr_surf = self.font.render(instr, True, COL_HUD_DIM)
        surface.blit(instr_surf, (x, y))

        # ── Selected unit info ──
        if selected_unit and selected_unit.is_active():
            y += 20
            utype = selected_unit.unit_type.name.capitalize()
            info = (f"{utype}  ATK {selected_unit.attack}  DEF {selected_unit.defense}  "
                    f"MP {selected_unit.mp_remaining}/{selected_unit.movement}")
            info_surf = self.font.render(info, True, COL_HUD_TEXT)
            surface.blit(info_surf, (x, y))

        # ── Town control (right side) ──
        towns = engine.game_map.towns()
        if towns:
            town_x = self.screen_w - 240
            ty = hud_y + 10
            # Vertical separator
            pygame.draw.line(surface, COL_HUD_BORDER,
                             (town_x - 15, hud_y + 6),
                             (town_x - 15, hud_y + HUD_HEIGHT - 6), 1)
            header = self.font.render("OBJECTIVES", True, COL_HUD_ACCENT)
            surface.blit(header, (town_x, ty))
            for town_hex in towns:
                ty += 18
                th = engine.game_map[town_hex]
                occupant = engine.registry.faction_at(town_hex)
                occ_name = occupant.name if occupant else "—"
                name = th.name or f"({town_hex.col},{town_hex.row})"
                if occupant == Faction.SOVIET:
                    col = COL_SOVIET_BG
                elif occupant == Faction.US:
                    col = COL_US_BG
                else:
                    col = COL_HUD_DIM
                town_surf = self.font.render(f"  {name}: {occ_name}", True, col)
                surface.blit(town_surf, (town_x, ty))
