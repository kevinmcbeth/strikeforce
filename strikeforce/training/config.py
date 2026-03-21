"""Hyperparameter configuration for RL training."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrainingConfig:
    """MaskablePPO training hyperparameters."""

    total_timesteps: int = 100_000
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    # Environment
    n_envs: int = 4
    # Evaluation
    eval_freq: int = 5000
    n_eval_episodes: int = 20
    # Checkpointing
    save_freq: int = 10000
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    # Enhanced metrics
    plot_freq: int = 50
    rolling_window: int = 100
    plot_dir: str = "logs/plots"
    # Elo tracking
    elo_snapshot_dir: str = "checkpoints/elo_snapshots"
    elo_eval_freq: int = 10_000
    elo_eval_games: int = 20
    # Log cleanup
    max_log_size_gb: float = 20.0
    cleanup_check_freq: int = 10_000

    @staticmethod
    def fast_test() -> TrainingConfig:
        """Quick config for smoke testing."""
        return TrainingConfig(
            total_timesteps=5000,
            n_steps=256,
            batch_size=32,
            n_envs=2,
            eval_freq=1000,
            n_eval_episodes=5,
            save_freq=2500,
            plot_freq=10,
            elo_eval_freq=2500,
            elo_eval_games=5,
        )
