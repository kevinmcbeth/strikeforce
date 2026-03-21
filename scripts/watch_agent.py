#!/usr/bin/env python3
"""Watch AI vs AI (or trained model vs AI) in Pygame with speed control."""

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame

from strikeforce.core.game_engine import GameEngine
from strikeforce.core.game_state import PassAction
from strikeforce.core.units import Faction
from strikeforce.core.rules import RuleSet
from strikeforce.ui.renderer import HexRenderer, HUD_HEIGHT
from strikeforce.gym_env.opponents import RandomOpponent, AggressiveOpponent, Opponent
from strikeforce.gym_env.action import get_action_mask, decode_action

SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 800

# Speed presets: name -> delay in seconds between actions
SPEED_PRESETS = [
    ("Very Slow", 2.0),
    ("Slow", 1.0),
    ("Normal", 0.5),
    ("Fast", 0.15),
    ("Very Fast", 0.03),
    ("Instant", 0.0),
]


class ModelOpponent(Opponent):
    """Opponent that uses a trained MaskablePPO model."""

    def __init__(self, model_path: str, faction: Faction):
        from sb3_contrib import MaskablePPO
        from strikeforce.gym_env.observation import encode_observation

        self.model = MaskablePPO.load(model_path)
        self.faction = faction
        self._encode = encode_observation

    def choose_action(self, engine, legal_actions):
        from strikeforce.gym_env.action import get_action_mask, decode_action

        obs = self._encode(engine, self.faction)
        mask = get_action_mask(engine)
        action_idx, _ = self.model.predict(obs, deterministic=True, action_masks=mask)
        action = decode_action(int(action_idx), engine)
        if action in legal_actions:
            return action
        return legal_actions[0]


def run_ai_game(
    rules: RuleSet,
    soviet_ai: Opponent,
    us_ai: Opponent,
    speed_idx: int = 1,
) -> None:
    """Run AI vs AI with Pygame visualization and speed control."""
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Strike Force One - AI vs AI")
    clock = pygame.time.Clock()

    renderer = HexRenderer(SCREEN_WIDTH, SCREEN_HEIGHT)
    renderer.init_fonts()

    engine = GameEngine.new_game(rules)
    paused = False
    current_speed = speed_idx
    games_played = 0
    soviet_wins = 0
    us_wins = 0
    draws = 0

    # Fonts for overlay
    overlay_font = pygame.font.SysFont("monospace", 16)
    big_font = pygame.font.SysFont("monospace", 24, bold=True)

    last_action_time = time.time()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                    break
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_n:
                    engine = GameEngine.new_game(rules)
                    last_action_time = time.time()
                elif event.key == pygame.K_UP or event.key == pygame.K_RIGHT:
                    current_speed = min(current_speed + 1, len(SPEED_PRESETS) - 1)
                elif event.key == pygame.K_DOWN or event.key == pygame.K_LEFT:
                    current_speed = max(current_speed - 1, 0)
                elif event.key == pygame.K_1:
                    current_speed = 0
                elif event.key == pygame.K_2:
                    current_speed = 1
                elif event.key == pygame.K_3:
                    current_speed = 2
                elif event.key == pygame.K_4:
                    current_speed = 3
                elif event.key == pygame.K_5:
                    current_speed = 4
                elif event.key == pygame.K_6:
                    current_speed = 5

        # AI plays if not paused and delay elapsed
        speed_name, delay = SPEED_PRESETS[current_speed]
        now = time.time()

        if not paused and not engine.game_over and (now - last_action_time) >= delay:
            faction = engine.phase.faction
            legal = engine.get_legal_actions()
            if legal:
                if faction == Faction.SOVIET:
                    action = soviet_ai.choose_action(engine, legal)
                else:
                    action = us_ai.choose_action(engine, legal)
                engine.apply_action(action)
            else:
                engine.apply_action(PassAction())
            last_action_time = now

        # Auto-restart after game over (with a pause)
        if engine.game_over and not paused and (now - last_action_time) >= max(delay, 1.5):
            if engine.winner == Faction.SOVIET:
                soviet_wins += 1
            elif engine.winner == Faction.US:
                us_wins += 1
            else:
                draws += 1
            games_played += 1
            engine = GameEngine.new_game(rules)
            last_action_time = now

        # Draw the game
        renderer.draw(
            surface=screen,
            engine=engine,
            selected_unit=None,
            highlighted_hexes={},
            pending_attackers=set(),
            pending_target=None,
        )

        # Speed / stats overlay (top-left of board area)
        y = 5
        controls = [
            f"Speed: {speed_name} (arrows/1-5)",
            f"{'PAUSED' if paused else 'PLAYING'} (SPACE to toggle)",
            f"N = restart   Q = quit",
        ]
        for text in controls:
            surf = overlay_font.render(text, True, (200, 200, 200), (30, 30, 30))
            screen.blit(surf, (5, y))
            y += 20

        # Win stats
        y += 5
        stats = [
            f"Games: {games_played}",
            f"Soviet: {soviet_wins}  US: {us_wins}  Draw: {draws}",
        ]
        if games_played > 0:
            stats.append(f"Soviet WR: {soviet_wins/games_played:.0%}  US WR: {us_wins/games_played:.0%}")
        for text in stats:
            surf = overlay_font.render(text, True, (180, 220, 180), (30, 30, 30))
            screen.blit(surf, (5, y))
            y += 20

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()

    if games_played:
        print(f"\nFinal stats after {games_played} games:")
        print(f"  Soviet: {soviet_wins}  US: {us_wins}  Draws: {draws}")
        print(f"  Soviet WR: {soviet_wins/games_played:.1%}  US WR: {us_wins/games_played:.1%}")


def main():
    parser = argparse.ArgumentParser(description="Watch AI vs AI in Strike Force One")
    parser.add_argument("--rules", choices=["basic", "advanced", "expert"], default="basic")
    parser.add_argument(
        "--soviet", choices=["random", "aggressive", "model"], default="random",
        help="Soviet AI type",
    )
    parser.add_argument(
        "--us", choices=["random", "aggressive", "model"], default="random",
        help="US AI type",
    )
    parser.add_argument("--soviet-model", type=str, default=None, help="Path to Soviet model .zip")
    parser.add_argument("--us-model", type=str, default=None, help="Path to US model .zip")
    parser.add_argument("--speed", type=int, default=2, choices=range(6),
                        help="Initial speed: 0=vslow 1=slow 2=normal 3=fast 4=vfast 5=instant")
    args = parser.parse_args()

    rules = {"basic": RuleSet.basic, "advanced": RuleSet.advanced, "expert": RuleSet.expert}[args.rules]()

    def make_ai(ai_type: str, model_path: str | None, faction: Faction) -> Opponent:
        if ai_type == "model":
            if not model_path:
                print(f"Error: --{faction.name.lower()}-model required when using model AI")
                sys.exit(1)
            return ModelOpponent(model_path, faction)
        elif ai_type == "aggressive":
            return AggressiveOpponent()
        return RandomOpponent()

    soviet_ai = make_ai(args.soviet, args.soviet_model, Faction.SOVIET)
    us_ai = make_ai(args.us, args.us_model, Faction.US)

    run_ai_game(rules, soviet_ai, us_ai, speed_idx=args.speed)


if __name__ == "__main__":
    main()
