"""Evaluate trained agents."""

from __future__ import annotations

from sb3_contrib import MaskablePPO

from strikeforce.core.rules import RuleSet
from strikeforce.core.units import Faction
from strikeforce.gym_env.env import StrikeForceEnv
from strikeforce.gym_env.opponents import RandomOpponent, AggressiveOpponent


def evaluate_model(
    model_path: str,
    n_games: int = 100,
    rules: RuleSet | None = None,
    opponent_type: str = "random",
    verbose: bool = True,
) -> dict:
    """Evaluate a trained model over n games.

    Returns dict with wins, losses, draws, win_rate.
    """
    if rules is None:
        rules = RuleSet.basic()

    if opponent_type == "aggressive":
        opponent = AggressiveOpponent()
    else:
        opponent = RandomOpponent()

    env = StrikeForceEnv(rules=rules, opponent=opponent)
    model = MaskablePPO.load(model_path)

    wins = losses = draws = 0

    for i in range(n_games):
        obs, info = env.reset()
        done = False
        while not done:
            mask = env.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=mask)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        winner = info.get("winner", "DRAW")
        if winner == "SOVIET":
            wins += 1
        elif winner == "US":
            losses += 1
        else:
            draws += 1

        if verbose and (i + 1) % 10 == 0:
            wr = wins / (i + 1)
            print(f"Game {i+1}/{n_games}: {wins}W/{losses}L/{draws}D (win rate: {wr:.1%})")

    total = wins + losses + draws
    result = {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / max(total, 1),
        "total": total,
    }
    if verbose:
        print(f"\nFinal: {wins}W/{losses}L/{draws}D -- Win rate: {result['win_rate']:.1%}")
    return result
