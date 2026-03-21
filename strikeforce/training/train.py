"""MaskablePPO training entry point."""

from __future__ import annotations

import os
from typing import Callable

from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

from strikeforce.core.rules import RuleSet
from strikeforce.core.units import Faction
from strikeforce.gym_env.env import StrikeForceEnv
from strikeforce.gym_env.opponents import RandomOpponent, AggressiveOpponent
from strikeforce.training.config import TrainingConfig
from strikeforce.training.callbacks import (
    WinRateCallback,
    EnhancedMetricsCallback,
    EloSnapshotCallback,
    LogCleanupCallback,
)


def make_env(
    rules: RuleSet,
    agent_faction: Faction = Faction.SOVIET,
    opponent_type: str = "random",
    seed: int = 0,
) -> Callable:
    """Create a function that returns a configured env (for vec envs)."""
    def _init() -> StrikeForceEnv:
        if opponent_type == "aggressive":
            opponent = AggressiveOpponent()
        else:
            opponent = RandomOpponent()
        env = StrikeForceEnv(
            rules=rules,
            agent_faction=agent_faction,
            opponent=opponent,
        )
        env.reset(seed=seed)
        return env
    return _init


def train(
    config: TrainingConfig | None = None,
    rules: RuleSet | None = None,
    opponent_type: str = "random",
    model_path: str | None = None,
) -> MaskablePPO:
    """Train a MaskablePPO agent.

    Args:
        config: Training hyperparameters.
        rules: Game rules to use.
        opponent_type: "random" or "aggressive".
        model_path: Path to load a pretrained model to continue training.

    Returns:
        Trained MaskablePPO model.
    """
    if config is None:
        config = TrainingConfig()
    if rules is None:
        rules = RuleSet.basic()

    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(config.plot_dir, exist_ok=True)
    os.makedirs(config.elo_snapshot_dir, exist_ok=True)

    # Create vectorized envs
    if config.n_envs > 1:
        env = SubprocVecEnv([
            make_env(rules, opponent_type=opponent_type, seed=i)
            for i in range(config.n_envs)
        ])
    else:
        env = DummyVecEnv([make_env(rules, opponent_type=opponent_type)])

    # Eval env (single, deterministic)
    eval_env = DummyVecEnv([make_env(rules, opponent_type=opponent_type, seed=999)])

    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=config.checkpoint_dir,
        log_path=config.log_dir,
        eval_freq=config.eval_freq,
        n_eval_episodes=config.n_eval_episodes,
        deterministic=True,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=config.save_freq,
        save_path=config.checkpoint_dir,
        name_prefix="sf1",
    )
    win_rate_callback = WinRateCallback(verbose=1)
    enhanced_metrics_callback = EnhancedMetricsCallback(
        plot_freq=config.plot_freq,
        rolling_window=config.rolling_window,
        plot_dir=config.plot_dir,
        verbose=1,
    )
    elo_callback = EloSnapshotCallback(
        rules=rules,
        snapshot_dir=config.elo_snapshot_dir,
        eval_freq=config.elo_eval_freq,
        eval_games=config.elo_eval_games,
        verbose=1,
    )
    cleanup_callback = LogCleanupCallback(
        log_dir=config.log_dir,
        checkpoint_dir=config.checkpoint_dir,
        max_size_gb=config.max_log_size_gb,
        check_freq=config.cleanup_check_freq,
        verbose=1,
    )

    # Create or load model
    if model_path:
        print(f"Loading model from {model_path}")
        model = MaskablePPO.load(model_path, env=env)
    else:
        model = MaskablePPO(
            "MultiInputPolicy",
            env,
            learning_rate=config.learning_rate,
            n_steps=config.n_steps,
            batch_size=config.batch_size,
            n_epochs=config.n_epochs,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            clip_range=config.clip_range,
            ent_coef=config.ent_coef,
            vf_coef=config.vf_coef,
            max_grad_norm=config.max_grad_norm,
            verbose=1,
            tensorboard_log=config.log_dir,
        )

    print(f"Training for {config.total_timesteps} timesteps vs {opponent_type} opponent")
    model.learn(
        total_timesteps=config.total_timesteps,
        callback=[
            eval_callback,
            checkpoint_callback,
            win_rate_callback,
            enhanced_metrics_callback,
            elo_callback,
            cleanup_callback,
        ],
        progress_bar=True,
    )

    final_path = os.path.join(config.checkpoint_dir, "final_model")
    model.save(final_path)
    print(f"Model saved to {final_path}")

    env.close()
    eval_env.close()

    return model
