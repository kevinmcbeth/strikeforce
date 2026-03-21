"""Gymnasium environment for Strike Force One."""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np

from strikeforce.core.game_engine import GameEngine
from strikeforce.core.game_state import (
    PassAction, MoveAction, CombatDeclareAction, RetreatAction,
)
from strikeforce.core.units import Faction
from strikeforce.core.rules import RuleSet
from strikeforce.core.hex_grid import COLS, ROWS
from strikeforce.gym_env.observation import encode_observation, get_observation_space
from strikeforce.gym_env.action import (
    TOTAL_ACTIONS,
    decode_action,
    get_action_mask,
)
from strikeforce.gym_env.reward import compute_reward
from strikeforce.gym_env.opponents import Opponent, RandomOpponent
from strikeforce.training.metrics import extract_episode_metrics


class StrikeForceEnv(gymnasium.Env):
    """Gymnasium environment wrapping the Strike Force One engine.

    The agent controls one faction. The opponent is auto-played during
    the opponent's phases.
    """

    metadata = {"render_modes": ["human"], "name": "StrikeForceOne-v0"}

    def __init__(
        self,
        rules: RuleSet | None = None,
        agent_faction: Faction = Faction.SOVIET,
        opponent: Opponent | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.rules = rules or RuleSet.basic()
        self.agent_faction = agent_faction
        self.opponent = opponent or RandomOpponent()
        self.render_mode = render_mode

        self.observation_space = get_observation_space()
        self.action_space = gymnasium.spaces.Discrete(TOTAL_ACTIONS)

        self.engine: GameEngine | None = None
        self._prev_town_count = 0
        self._prev_unit_count = 0
        self._prev_enemy_count = 0
        self._prev_board: np.ndarray | None = None

        # Per-episode tracking for enhanced metrics
        self._action_counts: dict[str, int] = {}
        self._combat_results_log: list[str] = []
        self._combat_attacker_counts: list[int] = []
        self._combat_locations: list[tuple[int, int]] = []
        self._attack_heatmap = np.zeros((COLS, ROWS), dtype=np.float32)

    def _reset_episode_tracking(self) -> None:
        """Reset per-episode metric counters."""
        self._action_counts = {
            "move": 0, "combat_declare": 0, "retreat": 0, "pass": 0,
        }
        self._combat_results_log = []
        self._combat_attacker_counts = []
        self._combat_locations = []
        self._attack_heatmap = np.zeros((COLS, ROWS), dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[dict, dict]:
        super().reset(seed=seed)
        self.engine = GameEngine.new_game(self.rules)
        self._reset_episode_tracking()
        self._prev_board = None

        # If opponent goes first, play their turn
        self._play_opponent_phases()

        self._update_prev_counts()
        obs = encode_observation(self.engine, self.agent_faction, prev_board=self._prev_board)
        self._prev_board = obs["board"].copy()
        return obs, {"action_mask": self.action_masks()}

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        assert self.engine is not None

        # Decode and apply agent action
        game_action = decode_action(action, self.engine)

        # Validate: if not legal, treat as pass
        legal = self.engine.get_legal_actions()
        if game_action not in legal:
            game_action = PassAction()

        # Track agent action type
        self._track_action(game_action)

        # Capture combat results from agent's actions
        log_idx_before = len(self.engine.combat_log)
        self.engine.apply_action(game_action)
        for result_name, num_attackers in self.engine.combat_log[log_idx_before:]:
            self._combat_results_log.append(result_name)

        # Play opponent phases until it's agent's turn again or game over
        self._play_opponent_phases()

        # Compute reward
        reward = compute_reward(
            self.engine,
            self.agent_faction,
            self._prev_town_count,
            self._prev_unit_count,
            self._prev_enemy_count,
        )
        self._update_prev_counts()

        terminated = self.engine.game_over
        truncated = False
        obs = encode_observation(self.engine, self.agent_faction, prev_board=self._prev_board)
        self._prev_board = obs["board"].copy()
        info = {"action_mask": self.action_masks()}

        if terminated:
            info["winner"] = self.engine.winner.name if self.engine.winner else "DRAW"
            # Pack rich episode metrics into info dict
            episode_metrics = extract_episode_metrics(self.engine)
            episode_metrics["action_counts"] = dict(self._action_counts)
            episode_metrics["combat_results_log"] = list(self._combat_results_log)
            episode_metrics["combat_attacker_counts"] = list(self._combat_attacker_counts)
            episode_metrics["combat_locations"] = list(self._combat_locations)
            episode_metrics["attack_heatmap"] = self._attack_heatmap.copy()
            info["episode_metrics"] = episode_metrics

        return obs, reward, terminated, truncated, info

    def _track_action(self, action) -> None:
        """Increment action type counters."""
        if isinstance(action, MoveAction):
            self._action_counts["move"] += 1
        elif isinstance(action, CombatDeclareAction):
            self._action_counts["combat_declare"] += 1
            self._combat_attacker_counts.append(len(action.attacker_ids))
            col, row = action.target_hex.col, action.target_hex.row
            self._combat_locations.append((col, row))
            self._attack_heatmap[col, row] += 1.0
        elif isinstance(action, RetreatAction):
            self._action_counts["retreat"] += 1
        elif isinstance(action, PassAction):
            self._action_counts["pass"] += 1

    def action_masks(self) -> np.ndarray:
        """Return boolean action mask for MaskablePPO."""
        if self.engine is None or self.engine.game_over:
            mask = np.zeros(TOTAL_ACTIONS, dtype=np.bool_)
            mask[0] = True  # pass
            return mask
        return get_action_mask(self.engine)

    def _play_opponent_phases(self) -> None:
        """Auto-play opponent until it's the agent's turn or game is over."""
        if self.engine is None:
            return

        # Snapshot combat log index to detect new results
        log_idx_before = len(self.engine.combat_log)

        max_steps = 500  # Safety limit
        steps = 0
        while (
            not self.engine.game_over
            and self.engine.phase.faction != self.agent_faction
            and steps < max_steps
        ):
            legal = self.engine.get_legal_actions()
            if not legal:
                self.engine.apply_action(PassAction())
            else:
                opp_action = self.opponent.choose_action(self.engine, legal)
                # Track opponent actions too
                self._track_action(opp_action)
                self.engine.apply_action(opp_action)
            steps += 1

        # Capture new combat results from engine combat log
        for result_name, num_attackers in self.engine.combat_log[log_idx_before:]:
            self._combat_results_log.append(result_name)

    def _update_prev_counts(self) -> None:
        if self.engine is None:
            return
        self._prev_town_count = sum(
            1 for town in self.engine.game_map.towns()
            if self.engine.registry.faction_at(town) == self.agent_faction
        )
        self._prev_unit_count = len(self.engine.registry.active_units(self.agent_faction))
        self._prev_enemy_count = len(
            self.engine.registry.active_units(self.agent_faction.opponent)
        )
