"""Training callbacks for enhanced metrics, Elo tracking, and log cleanup."""

from __future__ import annotations

import os
from collections import deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from strikeforce.core.hex_grid import COLS, ROWS
from strikeforce.training.plots import (
    plot_position_heatmap,
    plot_attack_heatmap,
    plot_combat_outcomes,
    plot_game_length_distribution,
    plot_town_control_timeline,
    plot_elo_curve,
    figure_to_numpy,
)
from strikeforce.training.elo import (
    EloSnapshot,
    should_snapshot,
    compute_elo_update,
    evaluate_against_snapshot,
)
from strikeforce.training.log_cleanup import cleanup_logs_and_checkpoints


class WinRateCallback(BaseCallback):
    """Logs win rate from evaluation episodes (legacy, kept for compatibility)."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.wins = 0
        self.losses = 0
        self.draws = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "winner" in info:
                winner = info["winner"]
                if winner == "SOVIET":
                    self.wins += 1
                elif winner == "US":
                    self.losses += 1
                else:
                    self.draws += 1

                total = self.wins + self.losses + self.draws
                if total > 0 and total % 10 == 0:
                    wr = self.wins / total
                    self.logger.record("custom/win_rate", wr)
                    self.logger.record("custom/total_games", total)
                    if self.verbose:
                        print(f"Win rate: {wr:.2%} ({self.wins}W/{self.losses}L/{self.draws}D)")
        return True


class EnhancedMetricsCallback(BaseCallback):
    """Collects rich episode metrics from parallel envs and logs to TensorBoard.

    Collects info["episode_metrics"] from all parallel envs, maintains rolling
    statistics, logs scalars every episode, and generates seaborn plots at
    configurable intervals.
    """

    def __init__(
        self,
        plot_freq: int = 50,
        rolling_window: int = 100,
        plot_dir: str = "logs/plots",
        metric_prefix: str = "metrics",
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.plot_freq = plot_freq
        self.rolling_window = rolling_window
        self.plot_dir = plot_dir
        self.metric_prefix = metric_prefix

        # Rolling metric deques
        self._game_lengths: deque[int] = deque(maxlen=rolling_window)
        self._win_flags: deque[float] = deque(maxlen=rolling_window)
        self._soviet_towns: deque[int] = deque(maxlen=rolling_window)
        self._us_towns: deque[int] = deque(maxlen=rolling_window)
        self._soviet_surviving: deque[int] = deque(maxlen=rolling_window)
        self._move_counts: deque[int] = deque(maxlen=rolling_window)
        self._combat_counts: deque[int] = deque(maxlen=rolling_window)
        self._pass_counts: deque[int] = deque(maxlen=rolling_window)
        self._total_action_counts: deque[int] = deque(maxlen=rolling_window)
        self._attacker_counts: deque[list[int]] = deque(maxlen=rolling_window)

        # Combat result tracking
        self._result_names = ["DE", "AE", "EX", "DR", "AR", "NE"]
        self._combat_result_counts: dict[str, deque[int]] = {
            name: deque(maxlen=rolling_window) for name in self._result_names
        }

        # Heatmap accumulators
        self._position_heatmap = np.zeros((COLS, ROWS), dtype=np.float32)
        self._attack_heatmap = np.zeros((COLS, ROWS), dtype=np.float32)

        self._episode_count = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode_metrics" not in info:
                continue

            m = info["episode_metrics"]
            self._episode_count += 1

            # Accumulate scalar metrics
            self._game_lengths.append(m.get("game_length", 0))
            winner = m.get("winner", "DRAW")
            self._win_flags.append(1.0 if winner == "SOVIET" else 0.0)
            self._soviet_towns.append(m.get("soviet_towns", 0))
            self._us_towns.append(m.get("us_towns", 0))
            self._soviet_surviving.append(m.get("soviet_units_surviving", 0))

            ac = m.get("action_counts", {})
            moves = ac.get("move", 0)
            combats = ac.get("combat_declare", 0)
            passes = ac.get("pass", 0)
            retreats = ac.get("retreat", 0)
            total = moves + combats + passes + retreats
            self._move_counts.append(moves)
            self._combat_counts.append(combats)
            self._pass_counts.append(passes)
            self._total_action_counts.append(max(total, 1))

            # Combat results
            results_log = m.get("combat_results_log", [])
            result_counts = {name: 0 for name in self._result_names}
            for r in results_log:
                if r in result_counts:
                    result_counts[r] += 1
            for name in self._result_names:
                self._combat_result_counts[name].append(result_counts[name])

            # Attacker counts
            self._attacker_counts.append(m.get("combat_attacker_counts", []))

            # Accumulate heatmaps
            pos_hm = m.get("position_heatmap")
            if pos_hm is not None:
                self._position_heatmap += np.array(pos_hm)
            atk_hm = m.get("attack_heatmap")
            if atk_hm is not None:
                self._attack_heatmap += np.array(atk_hm)

            # Log scalar metrics every episode
            self._log_scalars()

            # Generate plots at intervals
            if self._episode_count % self.plot_freq == 0:
                self._log_plots()

        return True

    def _log_scalars(self) -> None:
        if not self._game_lengths:
            return

        p = self.metric_prefix
        self.logger.record(f"{p}/avg_game_length", np.mean(self._game_lengths))
        self.logger.record(f"{p}/win_rate", np.mean(self._win_flags))
        self.logger.record(f"{p}/soviet_towns", np.mean(self._soviet_towns))
        self.logger.record(f"{p}/us_towns", np.mean(self._us_towns))
        self.logger.record(f"{p}/soviet_units_surviving", np.mean(self._soviet_surviving))

        total = sum(self._total_action_counts)
        if total > 0:
            self.logger.record(f"{p}/move_rate", sum(self._move_counts) / total)
            self.logger.record(f"{p}/combat_rate", sum(self._combat_counts) / total)
            self.logger.record(f"{p}/pass_rate", sum(self._pass_counts) / total)

        # Combat result rates
        total_results = sum(
            sum(self._combat_result_counts[name])
            for name in self._result_names
        )
        if total_results > 0:
            for name in self._result_names:
                rate = sum(self._combat_result_counts[name]) / total_results
                self.logger.record(f"{p}/combat_{name.lower()}_rate", rate)

        # Average attackers per combat
        all_atk = [a for counts in self._attacker_counts for a in counts]
        if all_atk:
            self.logger.record(f"{p}/avg_attackers_per_combat", np.mean(all_atk))

    def _log_plots(self) -> None:
        import matplotlib.pyplot as plt

        os.makedirs(self.plot_dir, exist_ok=True)

        try:
            # Position heatmap
            fig = plot_position_heatmap(self._position_heatmap)
            self.logger.record(
                f"{self.metric_prefix}_plots/position_heatmap",
                figure_to_numpy(fig),
                exclude=("stdout",),
            )
            plt.close(fig)

            # Attack heatmap
            fig = plot_attack_heatmap(self._attack_heatmap)
            self.logger.record(
                f"{self.metric_prefix}_plots/attack_heatmap",
                figure_to_numpy(fig),
                exclude=("stdout",),
            )
            plt.close(fig)

            # Combat outcomes
            if any(len(d) > 0 for d in self._combat_result_counts.values()):
                total_results_per_ep = []
                for i in range(len(next(iter(self._combat_result_counts.values())))):
                    ep_total = sum(
                        self._combat_result_counts[name][i]
                        for name in self._result_names
                    )
                    total_results_per_ep.append(max(ep_total, 1))

                results_history = {}
                for name in self._result_names:
                    vals = list(self._combat_result_counts[name])
                    results_history[name] = [
                        v / t for v, t in zip(vals, total_results_per_ep)
                    ]

                fig = plot_combat_outcomes(results_history)
                self.logger.record(
                    f"{self.metric_prefix}_plots/combat_outcomes",
                    figure_to_numpy(fig),
                    exclude=("stdout",),
                )
                plt.close(fig)

            # Game length distribution
            if self._game_lengths:
                fig = plot_game_length_distribution(list(self._game_lengths))
                self.logger.record(
                    f"{self.metric_prefix}_plots/game_length_dist",
                    figure_to_numpy(fig),
                    exclude=("stdout",),
                )
                plt.close(fig)

            # Town control timeline
            if self._soviet_towns:
                fig = plot_town_control_timeline(
                    list(self._soviet_towns), list(self._us_towns),
                )
                self.logger.record(
                    f"{self.metric_prefix}_plots/town_control",
                    figure_to_numpy(fig),
                    exclude=("stdout",),
                )
                plt.close(fig)

        except Exception as e:
            if self.verbose:
                print(f"Plot generation error: {e}")

    @property
    def position_heatmap(self) -> np.ndarray:
        return self._position_heatmap

    @property
    def attack_heatmap(self) -> np.ndarray:
        return self._attack_heatmap

    @property
    def episode_count(self) -> int:
        return self._episode_count


class EloSnapshotCallback(BaseCallback):
    """Saves model snapshots on a decaying schedule and evaluates Elo ratings."""

    def __init__(
        self,
        rules,
        snapshot_dir: str = "checkpoints/elo_snapshots",
        eval_freq: int = 10_000,
        eval_games: int = 20,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.rules = rules
        self.snapshot_dir = snapshot_dir
        self.eval_freq = eval_freq
        self.eval_games = eval_games

        self.snapshots: list[EloSnapshot] = []
        self.current_elo: float = 1500.0
        self._last_snapshot_step: int = 0
        self._last_eval_step: int = 0
        self._elo_timesteps: list[int] = []
        self._elo_ratings: list[float] = []

    def _on_step(self) -> bool:
        timestep = self.num_timesteps

        # Check if we should save a snapshot
        if should_snapshot(timestep, self._last_snapshot_step):
            self._save_snapshot(timestep)

        # Evaluate Elo at configured frequency
        if (
            self.snapshots
            and timestep - self._last_eval_step >= self.eval_freq
        ):
            self._evaluate_elo(timestep)
            self._last_eval_step = timestep

        return True

    def _save_snapshot(self, timestep: int) -> None:
        os.makedirs(self.snapshot_dir, exist_ok=True)
        path = os.path.join(self.snapshot_dir, f"snapshot_{timestep}.zip")
        self.model.save(path)
        self.snapshots.append(EloSnapshot(timestep=timestep, model_path=path))
        self._last_snapshot_step = timestep
        self.logger.record("elo/num_snapshots", len(self.snapshots))

        if self.verbose:
            print(f"Elo snapshot saved: {path}")

    def _evaluate_elo(self, timestep: int) -> None:
        if not self.snapshots:
            return

        # Select up to 3 opponents: earliest, middle, latest
        indices = set()
        indices.add(0)
        if len(self.snapshots) > 2:
            indices.add(len(self.snapshots) // 2)
        indices.add(len(self.snapshots) - 1)

        for idx in sorted(indices):
            snap = self.snapshots[idx]
            try:
                score = evaluate_against_snapshot(
                    self.model, snap.model_path, self.rules, self.eval_games,
                )
                self.current_elo, snap.elo = compute_elo_update(
                    self.current_elo, snap.elo, score,
                )
            except Exception as e:
                if self.verbose:
                    print(f"Elo eval error vs snapshot {idx}: {e}")

        self.logger.record("elo/current_rating", self.current_elo)
        self._elo_timesteps.append(timestep)
        self._elo_ratings.append(self.current_elo)

        if self.verbose:
            print(f"Elo: {self.current_elo:.0f} (vs {len(indices)} snapshots)")

    def log_elo_plot(self) -> None:
        """Generate and log Elo curve plot. Called by EnhancedMetricsCallback."""
        if not self._elo_timesteps:
            return

        import matplotlib.pyplot as plt
        fig = plot_elo_curve(self._elo_timesteps, self._elo_ratings)
        self.logger.record(
            "plots/elo_curve",
            figure_to_numpy(fig),
            exclude=("stdout",),
        )
        plt.close(fig)


class LogCleanupCallback(BaseCallback):
    """Periodically cleans up old logs and checkpoints to stay under disk limit."""

    def __init__(
        self,
        log_dir: str = "logs",
        checkpoint_dir: str = "checkpoints",
        max_size_gb: float = 20.0,
        check_freq: int = 10_000,
        protected: set[str] | None = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.checkpoint_dir = checkpoint_dir
        self.max_size_gb = max_size_gb
        self.check_freq = check_freq
        self.protected = protected or {
            "best_model.zip", "final_model.zip", "elo_snapshots",
        }
        self._last_check_step = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_check_step >= self.check_freq:
            deleted = cleanup_logs_and_checkpoints(
                self.log_dir,
                self.checkpoint_dir,
                self.max_size_gb,
                self.protected,
            )
            if deleted > 0:
                self.logger.record("cleanup/files_deleted", deleted)
                if self.verbose:
                    print(f"Cleanup: deleted {deleted} files")
            self._last_check_step = self.num_timesteps

        return True
