"""Main Pygame game loop."""

from __future__ import annotations

import pygame
import sys

from strikeforce.core.game_engine import GameEngine
from strikeforce.core.game_state import PassAction
from strikeforce.core.rules import RuleSet, RuleLevel
from strikeforce.ui.renderer import HexRenderer, HUD_HEIGHT
from strikeforce.ui.input_handler import InputHandler


SCREEN_WIDTH = 1024
SCREEN_HEIGHT = 768
FPS = 30


def run_game(rules: RuleSet | None = None) -> None:
    """Launch the game with Pygame."""
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Strike Force One")
    clock = pygame.time.Clock()

    renderer = HexRenderer(SCREEN_WIDTH, SCREEN_HEIGHT)
    renderer.init_fonts()
    input_handler = InputHandler()

    engine = GameEngine.new_game(rules)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break

            if event.type == pygame.KEYDOWN:
                action = None

                if event.key == pygame.K_q:
                    running = False
                    break

                elif event.key == pygame.K_n:
                    # New game
                    engine = GameEngine.new_game(rules)
                    input_handler.reset()
                    continue

                elif event.key == pygame.K_SPACE:
                    action = input_handler.handle_space(engine)

                elif event.key == pygame.K_RETURN:
                    action = input_handler.handle_enter(engine)

                elif event.key == pygame.K_ESCAPE:
                    input_handler.handle_escape()

                if action is not None and not engine.game_over:
                    engine.apply_action(action)
                    # After movement pass, deselect
                    if isinstance(action, PassAction):
                        input_handler.reset()

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if not engine.game_over:
                    mx, my = event.pos
                    action = input_handler.handle_click(mx, my, engine, renderer)
                    if action is not None:
                        engine.apply_action(action)

        # Draw
        highlights = input_handler.get_highlighted_hexes(engine)
        renderer.draw(
            surface=screen,
            engine=engine,
            selected_unit=input_handler.selected_unit,
            highlighted_hexes=highlights,
            pending_attackers=set(input_handler.pending_attacker_ids),
            pending_target=input_handler.pending_target,
        )
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
