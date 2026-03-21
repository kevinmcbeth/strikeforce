"""Hex grid renderer using Pygame."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pygame

from strikeforce.core.hex_grid import Hex, COLS, ROWS, all_hexes, hex_neighbors
from strikeforce.core.terrain import TerrainType
from strikeforce.core.units import Faction, Unit
from strikeforce.core.game_state import MoveAction, CombatDeclareAction, RetreatAction

if TYPE_CHECKING:
    from strikeforce.core.game_engine import GameEngine

# Colors
COL_BG = (40, 44, 52)
COL_CLEAR = (160, 180, 140)
COL_CLEAR_BORDER = (120, 140, 100)
COL_FOREST = (34, 90, 34)
COL_FOREST_BORDER = (20, 60, 20)
COL_TOWN = (180, 160, 120)
COL_TOWN_BORDER = (140, 120, 80)
COL_SOVIET = (200, 50, 50)
COL_SOVIET_DARK = (150, 30, 30)
COL_US = (50, 120, 200)
COL_US_DARK = (30, 80, 150)
COL_SELECTED = (255, 255, 100)
COL_MOVE_HIGHLIGHT = (100, 255, 100, 120)
COL_ATTACK_HIGHLIGHT = (255, 80, 80, 120)
COL_RETREAT_HIGHLIGHT = (255, 200, 50, 120)
COL_TEXT = (230, 230, 230)
COL_TEXT_DARK = (30, 30, 30)
COL_HUD_BG = (30, 34, 42)
COL_COMBAT_PENDING = (255, 160, 0)


HUD_HEIGHT = 100


class HexRenderer:
    """Renders the hex grid, units, and HUD."""

    def __init__(self, screen_width: int, screen_height: int) -> None:
        self.screen_w = screen_width
        self.screen_h = screen_height
        self.board_h = screen_height - HUD_HEIGHT

        # Calculate hex size to fit the board
        # Flat-top hex: width = 2*size, height = sqrt(3)*size
        # Grid width: (COLS-1) * 1.5 * size + 2 * size = (1.5*COLS + 0.5) * size
        # Grid height: (ROWS - 0.5) * sqrt(3) * size  (with offset)
        margin = 20
        size_by_width = (screen_width - 2 * margin) / (1.5 * COLS + 0.5)
        size_by_height = (self.board_h - 2 * margin) / ((ROWS + 0.5) * math.sqrt(3))
        self.hex_size = min(size_by_width, size_by_height)

        # Centering offsets
        grid_w = (1.5 * COLS + 0.5) * self.hex_size
        grid_h = (ROWS + 0.5) * math.sqrt(3) * self.hex_size
        self.offset_x = (screen_width - grid_w) / 2 + self.hex_size
        self.offset_y = (self.board_h - grid_h) / 2 + math.sqrt(3) / 2 * self.hex_size

        self.font: pygame.font.Font | None = None
        self.small_font: pygame.font.Font | None = None
        self.big_font: pygame.font.Font | None = None

    def init_fonts(self) -> None:
        self.font = pygame.font.SysFont("monospace", max(12, int(self.hex_size * 0.35)))
        self.small_font = pygame.font.SysFont("monospace", max(10, int(self.hex_size * 0.25)))
        self.big_font = pygame.font.SysFont("monospace", max(16, int(self.hex_size * 0.5)))

    def hex_to_pixel(self, h: Hex) -> tuple[float, float]:
        """Convert hex offset coords to pixel center."""
        x = self.offset_x + h.col * 1.5 * self.hex_size
        y = self.offset_y + h.row * math.sqrt(3) * self.hex_size
        if h.col & 1:
            y += math.sqrt(3) / 2 * self.hex_size
        return x, y

    def pixel_to_hex(self, px: float, py: float) -> Hex | None:
        """Convert pixel coords to nearest hex. Returns None if out of bounds."""
        best = None
        best_dist = float("inf")
        for h in all_hexes():
            cx, cy = self.hex_to_pixel(h)
            d = (px - cx) ** 2 + (py - cy) ** 2
            if d < best_dist:
                best_dist = d
                best = h
        # Only return if click is reasonably close to hex center
        if best and best_dist < (self.hex_size * 1.1) ** 2:
            return best
        return None

    def _hex_corners(self, cx: float, cy: float) -> list[tuple[float, float]]:
        """Get the 6 corners of a flat-top hex centered at (cx, cy)."""
        corners = []
        for i in range(6):
            angle = math.radians(60 * i)
            corners.append((
                cx + self.hex_size * math.cos(angle),
                cy + self.hex_size * math.sin(angle),
            ))
        return corners

    def draw(
        self,
        surface: pygame.Surface,
        engine: GameEngine,
        selected_unit: Unit | None = None,
        highlighted_hexes: dict[Hex, str] | None = None,
        pending_attackers: set[int] | None = None,
        pending_target: Hex | None = None,
    ) -> None:
        """Draw the full game view."""
        surface.fill(COL_BG)
        self._draw_board(surface, engine, selected_unit, highlighted_hexes,
                         pending_attackers, pending_target)
        self._draw_hud(surface, engine, selected_unit)

    def _terrain_colors(self, terrain: TerrainType) -> tuple:
        if terrain == TerrainType.FOREST:
            return COL_FOREST, COL_FOREST_BORDER
        elif terrain == TerrainType.TOWN:
            return COL_TOWN, COL_TOWN_BORDER
        return COL_CLEAR, COL_CLEAR_BORDER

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
            fill, border = self._terrain_colors(terrain)

            # Draw hex fill
            pygame.draw.polygon(surface, fill, corners)

            # Highlight overlay
            if h in highlighted_hexes:
                overlay = pygame.Surface((self.hex_size * 2.2, self.hex_size * 2.2), pygame.SRCALPHA)
                kind = highlighted_hexes[h]
                if kind == "move":
                    col = (100, 255, 100, 80)
                elif kind == "attack":
                    col = (255, 80, 80, 80)
                elif kind == "retreat":
                    col = (255, 200, 50, 80)
                else:
                    col = (200, 200, 200, 60)
                local_corners = [(x - cx + self.hex_size * 1.1, y - cy + self.hex_size * 1.1) for x, y in corners]
                pygame.draw.polygon(overlay, col, local_corners)
                surface.blit(overlay, (cx - self.hex_size * 1.1, cy - self.hex_size * 1.1))

            # Pending combat target
            if h == pending_target:
                pygame.draw.polygon(surface, COL_COMBAT_PENDING, corners, 3)

            # Hex border
            pygame.draw.polygon(surface, border, corners, 2)

            # Coord label
            if self.small_font:
                label = self.small_font.render(f"{h.col},{h.row}", True, (80, 80, 80))
                surface.blit(label, (cx - label.get_width() // 2, cy - self.hex_size * 0.75))

            # Town name
            if terrain == TerrainType.TOWN and self.small_font:
                th = engine.game_map[h]
                if th.name:
                    name_surf = self.small_font.render(th.name, True, COL_TEXT_DARK)
                    surface.blit(name_surf, (cx - name_surf.get_width() // 2,
                                             cy + self.hex_size * 0.55))

        # Draw units
        for unit in engine.registry.all_units():
            if not unit.is_active():
                continue
            self._draw_unit(surface, unit, engine, selected_unit, pending_attackers)

        # Draw pending combat lines
        for combat in engine.pending_combats:
            tx, ty = self.hex_to_pixel(combat.target_hex)
            for aid in combat.attacker_ids:
                attacker = engine.registry.get(aid)
                if attacker and attacker.position:
                    ax, ay = self.hex_to_pixel(attacker.position)
                    pygame.draw.line(surface, COL_COMBAT_PENDING, (ax, ay), (tx, ty), 2)

    def _draw_unit(
        self,
        surface: pygame.Surface,
        unit: Unit,
        engine: GameEngine,
        selected_unit: Unit | None,
        pending_attackers: set[int],
    ) -> None:
        cx, cy = self.hex_to_pixel(unit.position)
        radius = self.hex_size * 0.4

        # Stack offset: if multiple units at same hex, offset vertically
        same_hex = engine.registry.units_at(unit.position)
        if len(same_hex) > 1:
            idx = same_hex.index(unit)
            cy += (idx - 0.5) * radius * 0.8

        # Colors
        if unit.faction == Faction.SOVIET:
            fill = COL_SOVIET
            dark = COL_SOVIET_DARK
        else:
            fill = COL_US
            dark = COL_US_DARK

        # Draw unit circle
        pygame.draw.circle(surface, dark, (int(cx), int(cy)), int(radius))
        pygame.draw.circle(surface, fill, (int(cx), int(cy)), int(radius - 2))

        # Selected highlight
        is_selected = selected_unit and unit.id == selected_unit.id
        is_pending = unit.id in pending_attackers
        if is_selected:
            pygame.draw.circle(surface, COL_SELECTED, (int(cx), int(cy)), int(radius + 3), 3)
        elif is_pending:
            pygame.draw.circle(surface, COL_COMBAT_PENDING, (int(cx), int(cy)), int(radius + 3), 2)

        # Unit label (attack/defense)
        if self.small_font:
            label = f"{unit.attack}/{unit.defense}"
            text = self.small_font.render(label, True, COL_TEXT)
            surface.blit(text, (cx - text.get_width() // 2, cy - text.get_height() // 2))

        # MP remaining indicator
        if self.small_font and engine.phase.is_movement:
            mp_text = self.small_font.render(f"{unit.mp_remaining}", True, COL_TEXT)
            surface.blit(mp_text, (cx - mp_text.get_width() // 2, cy + radius * 0.6))

    def _draw_hud(
        self,
        surface: pygame.Surface,
        engine: GameEngine,
        selected_unit: Unit | None,
    ) -> None:
        hud_y = self.board_h
        pygame.draw.rect(surface, COL_HUD_BG, (0, hud_y, self.screen_w, HUD_HEIGHT))
        pygame.draw.line(surface, (80, 80, 80), (0, hud_y), (self.screen_w, hud_y), 2)

        if not self.font or not self.big_font:
            return

        x = 15
        y = hud_y + 10

        # Turn and phase
        faction_name = engine.phase.faction.name if engine.phase.faction else "---"
        phase_label = engine.phase.name.replace("SOVIET_", "").replace("US_", "")
        if engine.game_over:
            if engine.winner:
                turn_text = f"GAME OVER - {engine.winner.name} WINS!"
            else:
                turn_text = "GAME OVER - DRAW"
        else:
            turn_text = f"Turn {engine.turn}/{engine.rules.max_turns}   {faction_name}   {phase_label}"

        text_surf = self.big_font.render(turn_text, True, COL_TEXT)
        surface.blit(text_surf, (x, y))

        # Instructions
        y += 30
        if engine.phase.is_movement:
            instr = "Click unit to select, click hex to move, SPACE to end movement"
        elif engine.phase.is_combat_declare:
            instr = "Click your unit then enemy to attack, SPACE to resolve combats"
        elif engine.phase.is_retreat:
            instr = "Click hex to retreat unit"
        elif engine.game_over:
            instr = "Press N for new game, Q to quit"
        else:
            instr = ""
        instr_surf = self.font.render(instr, True, (160, 160, 160))
        surface.blit(instr_surf, (x, y))

        # Selected unit info
        if selected_unit and selected_unit.is_active():
            y += 20
            info = (f"Unit {selected_unit.id} ({selected_unit.faction.name}) "
                    f"ATK:{selected_unit.attack} DEF:{selected_unit.defense} "
                    f"MP:{selected_unit.mp_remaining}/{selected_unit.movement}")
            info_surf = self.font.render(info, True, COL_TEXT)
            surface.blit(info_surf, (x, y))

        # Town control
        towns = engine.game_map.towns()
        town_x = self.screen_w - 250
        ty = hud_y + 10
        town_header = self.font.render("Towns:", True, COL_TEXT)
        surface.blit(town_header, (town_x, ty))
        for town_hex in towns:
            ty += 18
            th = engine.game_map[town_hex]
            occupant = engine.registry.faction_at(town_hex)
            occ_name = occupant.name if occupant else "---"
            name = th.name or f"({town_hex.col},{town_hex.row})"
            col = COL_SOVIET if occupant == Faction.SOVIET else (
                COL_US if occupant == Faction.US else (140, 140, 140))
            town_surf = self.font.render(f"  {name}: {occ_name}", True, col)
            surface.blit(town_surf, (town_x, ty))
