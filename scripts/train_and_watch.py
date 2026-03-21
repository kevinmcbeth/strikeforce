#!/usr/bin/env python3
"""Train an RL agent with self-play and live Pygame visualization.

Both sides learn: the agent trains as Soviet, while the US opponent
is a frozen copy of the model that updates after each training batch.

Shows live charts of win rate, reward, entropy, and pass rate.
Includes training heatmap overlays (toggle with H key).
"""

import argparse
import sys
import os
import time
import threading
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame
import numpy as np

from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from strikeforce.core.game_engine import GameEngine
from strikeforce.core.game_state import PassAction, MoveAction, CombatDeclareAction, RetreatAction
from strikeforce.core.units import Faction
from strikeforce.core.rules import RuleSet
from strikeforce.core.hex_grid import Hex, COLS, ROWS
from strikeforce.ui.renderer import HexRenderer, HUD_HEIGHT
from strikeforce.gym_env.env import StrikeForceEnv
from strikeforce.gym_env.opponents import RandomOpponent, AggressiveOpponent, SelfPlayOpponent
from strikeforce.gym_env.observation import encode_observation
from strikeforce.gym_env.action import (
    TOTAL_ACTIONS, decode_action, get_action_mask, encode_action,
)

LOG_WIDTH = 300
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 800

SPEED_PRESETS = [
    ("Slow", 0.8),
    ("Normal", 0.35),
    ("Fast", 0.1),
    ("Quick", 0.03),
    ("Instant", 0.0),
]

# Chart colors
CHART_BG = (20, 22, 28)
CHART_GRID = (45, 48, 55)
CHART_WIN_RATE = (80, 220, 120)
CHART_REWARD = (100, 160, 255)
CHART_ENTROPY = (255, 180, 80)
CHART_PASS_RATE = (200, 140, 255)

# Heatmap modes
HEATMAP_ACTION_PROBS = 0
HEATMAP_POSITION = 1
HEATMAP_ATTACK = 2
HEATMAP_MODE_NAMES = ["Action Probs", "Position Heatmap", "Attack Heatmap"]


# ── Heatmap Accumulator ─────────────────────────────────────────────────

class HeatmapAccumulator:
    """Accumulates position and attack heatmap data over recent episodes."""

    def __init__(self, max_episodes: int = 50) -> None:
        self.max_episodes = max_episodes
        self._position_history: deque[np.ndarray] = deque(maxlen=max_episodes)
        self._attack_history: deque[np.ndarray] = deque(maxlen=max_episodes)

    def add_episode(self, episode_metrics: dict) -> None:
        pos_hm = episode_metrics.get("position_heatmap")
        if pos_hm is not None:
            self._position_history.append(np.array(pos_hm))

        atk_hm = episode_metrics.get("attack_heatmap")
        if atk_hm is not None:
            self._attack_history.append(np.array(atk_hm))

    @property
    def position_heatmap(self) -> np.ndarray:
        if not self._position_history:
            return np.zeros((COLS, ROWS), dtype=np.float32)
        return np.sum(self._position_history, axis=0)

    @property
    def attack_heatmap(self) -> np.ndarray:
        if not self._attack_history:
            return np.zeros((COLS, ROWS), dtype=np.float32)
        return np.sum(self._attack_history, axis=0)


# ── Metrics tracker ──────────────────────────────────────────────────────

class MetricsHistory:
    def __init__(self, max_points: int = 500) -> None:
        self.max_points = max_points
        self.timesteps: list[int] = []
        self.win_rates: list[float] = []
        self.mean_rewards: list[float] = []
        self.entropy: list[float] = []
        self.pass_rates: list[float] = []

        self._episode_rewards: deque[float] = deque(maxlen=50)
        self._episode_wins: deque[bool] = deque(maxlen=50)
        self._pass_count = 0
        self._total_actions = 0

    def record_episode(self, reward: float, won: bool) -> None:
        self._episode_rewards.append(reward)
        self._episode_wins.append(won)

    def record_action(self, is_pass: bool) -> None:
        if is_pass:
            self._pass_count += 1
        self._total_actions += 1

    def record_batch(self, timesteps: int, entropy: float = 0) -> None:
        self.timesteps.append(timesteps)
        self.win_rates.append(
            sum(self._episode_wins) / len(self._episode_wins) if self._episode_wins else 0.0
        )
        self.mean_rewards.append(
            sum(self._episode_rewards) / len(self._episode_rewards) if self._episode_rewards else 0.0
        )
        self.entropy.append(entropy)
        self.pass_rates.append(
            self._pass_count / self._total_actions if self._total_actions > 0 else 0.0
        )
        if len(self.timesteps) > self.max_points:
            for lst in [self.timesteps, self.win_rates, self.mean_rewards,
                        self.entropy, self.pass_rates]:
                del lst[0]


# ── Metrics callback ─────────────────────────────────────────────────────

class MetricsCallback(BaseCallback):
    def __init__(self, metrics: MetricsHistory, stats: dict,
                 heatmap_accum: HeatmapAccumulator | None = None):
        super().__init__(verbose=0)
        self.metrics = metrics
        self.stats = stats
        self.heatmap_accum = heatmap_accum

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "winner" in info:
                won = info["winner"] == "SOVIET"
                ep_reward = info.get("episode", {}).get("r", 0.0)
                self.metrics.record_episode(ep_reward, won)
                if won:
                    self.stats["train_wins"] = self.stats.get("train_wins", 0) + 1
                elif info["winner"] == "US":
                    self.stats["train_losses"] = self.stats.get("train_losses", 0) + 1
                else:
                    self.stats["train_draws"] = self.stats.get("train_draws", 0) + 1

                # Feed episode metrics to heatmap accumulator
                if self.heatmap_accum and "episode_metrics" in info:
                    self.heatmap_accum.add_episode(info["episode_metrics"])
        return True


# ── Chart drawing ────────────────────────────────────────────────────────

def draw_chart(
    surface: pygame.Surface,
    rect: pygame.Rect,
    data: list[float],
    color: tuple,
    label: str,
    font: pygame.font.Font,
    y_range: tuple[float, float] | None = None,
) -> None:
    pygame.draw.rect(surface, CHART_BG, rect)
    pygame.draw.rect(surface, CHART_GRID, rect, 1)

    lbl = font.render(label, True, color)
    surface.blit(lbl, (rect.x + 4, rect.y + 2))

    if len(data) < 2:
        nd = font.render("waiting...", True, (80, 80, 80))
        surface.blit(nd, (rect.centerx - nd.get_width() // 2, rect.centery - 5))
        return

    if y_range:
        y_min, y_max = y_range
    else:
        y_min, y_max = min(data), max(data)
        m = (y_max - y_min) * 0.1 + 0.001
        y_min -= m
        y_max += m

    pad_top, pad_bottom, pad_lr = 16, 4, 4
    px = rect.x + pad_lr
    py = rect.y + pad_top
    pw = rect.width - 2 * pad_lr
    ph = rect.height - pad_top - pad_bottom

    for i in range(5):
        gy = py + int(ph * i / 4)
        pygame.draw.line(surface, CHART_GRID, (px, gy), (px + pw, gy), 1)

    n = len(data)
    points = []
    for i, v in enumerate(data):
        x = px + int(pw * i / (n - 1))
        t = max(0, min(1, (v - y_min) / (y_max - y_min) if y_max != y_min else 0.5))
        points.append((x, py + int(ph * (1 - t))))

    if len(points) >= 2:
        pygame.draw.lines(surface, color, False, points, 2)

    val = data[-1]
    vs = f"{val:.2f}" if abs(val) < 10 else f"{val:.1f}"
    surface.blit(font.render(vs, True, color), (rect.right - font.size(vs)[0] - 4, rect.y + 2))


def draw_charts_panel(surface: pygame.Surface, metrics: MetricsHistory, rect: pygame.Rect) -> None:
    font = pygame.font.SysFont("monospace", 11)
    pygame.draw.rect(surface, CHART_BG, rect)

    tf = pygame.font.SysFont("monospace", 14, bold=True)
    t = tf.render("-- Learning Progress --", True, (180, 200, 180))
    surface.blit(t, (rect.centerx - t.get_width() // 2, rect.y + 4))

    margin, title_h, n_charts = 6, 22, 4
    ch = (rect.height - title_h - margin * (n_charts - 1)) // n_charts
    cw = rect.width - 2 * margin
    x = rect.x + margin
    y = rect.y + title_h

    draw_chart(surface, pygame.Rect(x, y, cw, ch), metrics.win_rates, CHART_WIN_RATE, "Win Rate", font, (0, 1))
    y += ch + margin
    draw_chart(surface, pygame.Rect(x, y, cw, ch), metrics.mean_rewards, CHART_REWARD, "Mean Reward", font)
    y += ch + margin
    draw_chart(surface, pygame.Rect(x, y, cw, ch), metrics.entropy, CHART_ENTROPY, "Entropy", font)
    y += ch + margin
    draw_chart(surface, pygame.Rect(x, y, cw, ch), metrics.pass_rates, CHART_PASS_RATE, "Pass Rate", font, (0, 1))


# ── Action probability heatmap ───────────────────────────────────────────

def get_model_action_probs(model, engine, faction):
    import torch
    obs = encode_observation(engine, faction)
    mask = get_action_mask(engine)
    obs_t = {k: torch.FloatTensor(v).unsqueeze(0).to(model.device) for k, v in obs.items()}
    mask_t = torch.BoolTensor(mask).unsqueeze(0).to(model.device)
    with torch.no_grad():
        dist = model.policy.get_distribution(obs_t, action_masks=mask_t)
        probs = dist.distribution.probs.cpu().numpy()[0]

    hex_probs: dict[Hex, float] = {}
    pass_prob = float(probs[0])
    for action in engine.get_legal_actions():
        idx = encode_action(action, engine)
        p = float(probs[idx])
        dest = None
        if isinstance(action, MoveAction):
            dest = action.destination
        elif isinstance(action, RetreatAction):
            dest = action.destination
        elif isinstance(action, CombatDeclareAction):
            dest = action.target_hex
        if dest is not None:
            hex_probs[dest] = hex_probs.get(dest, 0.0) + p
    return hex_probs, pass_prob


def draw_action_probs(surface, renderer, hex_probs, pass_prob=0.0, faction=None):
    if not hex_probs:
        return
    max_p = max(hex_probs.values())
    if max_p < 0.001:
        return

    font = pygame.font.SysFont("monospace", 11)

    # Soviet = green heatmap, US = blue heatmap
    is_soviet = faction == Faction.SOVIET or faction is None
    for h, p in hex_probs.items():
        cx, cy = renderer.hex_to_pixel(h)
        intensity = p / max_p
        alpha = int(40 + 140 * intensity)
        if is_soviet:
            r, g, b = int(60 * (1 - intensity)), int(100 + 155 * intensity), int(60 * (1 - intensity))
        else:
            r, g, b = int(60 * (1 - intensity)), int(60 * (1 - intensity)), int(100 + 155 * intensity)

        corners = renderer._hex_corners(cx, cy)
        size = int(renderer.hex_size * 2.2)
        overlay = pygame.Surface((size, size), pygame.SRCALPHA)
        ox = renderer.hex_size * 1.1
        local_corners = [(x - cx + ox, y - cy + ox) for x, y in corners]
        pygame.draw.polygon(overlay, (r, g, b, alpha), local_corners)
        surface.blit(overlay, (cx - ox, cy - ox))

        if p > 0.01:
            pct = font.render(f"{p:.0%}", True, (255, 255, 255))
            surface.blit(pct, (cx - pct.get_width() // 2, cy + renderer.hex_size * 0.25))

    if pass_prob > 0.001:
        col = (255, 200, 100) if is_soviet else (150, 180, 255)
        label = "S" if is_soviet else "U"
        pt = font.render(f"{label} PASS: {pass_prob:.0%}", True, col)
        y_off = renderer.board_h - 20 if is_soviet else renderer.board_h - 36
        surface.blit(pt, (5, y_off))


# ── Training heatmap overlay ────────────────────────────────────────────

def draw_training_heatmap(surface, renderer, heatmap: np.ndarray, color_base: tuple[int, int, int]):
    """Render hex overlay with alpha-blended colors per hex intensity."""
    max_val = heatmap.max()
    if max_val < 0.001:
        return

    font = pygame.font.SysFont("monospace", 9)

    for col in range(COLS):
        for row in range(ROWS):
            val = heatmap[col, row]
            if val < 0.001:
                continue

            h = Hex(col, row)
            cx, cy = renderer.hex_to_pixel(h)
            intensity = val / max_val
            alpha = int(30 + 180 * intensity)
            r = int(color_base[0] * intensity)
            g = int(color_base[1] * intensity)
            b = int(color_base[2] * intensity)

            corners = renderer._hex_corners(cx, cy)
            size = int(renderer.hex_size * 2.2)
            overlay = pygame.Surface((size, size), pygame.SRCALPHA)
            ox = renderer.hex_size * 1.1
            local_corners = [(x - cx + ox, y - cy + ox) for x, y in corners]
            pygame.draw.polygon(overlay, (r, g, b, alpha), local_corners)
            surface.blit(overlay, (cx - ox, cy - ox))

            # Show value for higher intensities
            if intensity > 0.3:
                txt = font.render(f"{val:.0f}", True, (255, 255, 255))
                surface.blit(txt, (cx - txt.get_width() // 2, cy - txt.get_height() // 2))


# ── Training stats ───────────────────────────────────────────────────────

def draw_training_stats(surface, stats, x, y, w):
    font = pygame.font.SysFont("monospace", 13)
    bold = pygame.font.SysFont("monospace", 14, bold=True)

    surface.blit(bold.render("-- Self-Play Training --", True, (180, 220, 180)),
                 (x + (w - bold.size("-- Self-Play Training --")[0]) // 2, y))
    y += 20

    lines = [
        (f"Steps: {stats.get('timesteps', 0):,} / {stats.get('total_steps', '?'):,}", (190, 190, 190)),
        (f"Batch: {stats.get('batch', 0)} / {stats.get('total_batches', '?')}", (150, 150, 150)),
    ]

    games = stats.get('games', 0)
    if games > 0:
        wr = stats['wins'] / games
        wr_col = (100, 255, 100) if wr >= 0.6 else (255, 255, 100) if wr >= 0.4 else (255, 120, 120)
        lines.append((f"Demo: {stats['wins']}W {stats['losses']}L {stats['draws']}D ({wr:.0%})", wr_col))

    tg = stats.get('train_wins', 0) + stats.get('train_losses', 0) + stats.get('train_draws', 0)
    if tg > 0:
        twr = stats['train_wins'] / tg
        lines.append((f"Train: {tg} games ({twr:.0%} WR)", (160, 160, 160)))

    lines.append(("", None))
    lines.append(("Both sides use the model.", (120, 180, 220)))
    lines.append(("Soviet = live model (green)", (220, 100, 100)))
    lines.append(("US = frozen copy (blue)", (100, 150, 220)))

    # Heatmap mode indicator
    hm_mode = stats.get("heatmap_mode", 0)
    lines.append((f"Heatmap: {HEATMAP_MODE_NAMES[hm_mode]} (H)", (200, 200, 120)))

    show_every = stats.get("show_every", 1)
    if show_every > 1:
        lines.append((f"Show every: {show_every} batches", (140, 160, 180)))

    phase = stats.get("phase", "")
    if phase == "training":
        lines.append(("TRAINING...", (255, 200, 80)))
    elif phase == "demo":
        lines.append(("Demo game", (100, 200, 255)))
    elif phase == "complete":
        lines.append(("COMPLETE - model saved", (100, 255, 100)))

    for text, col in lines:
        if col is None:
            y += 4
            continue
        surface.blit(font.render(text, True, col), (x + 8, y))
        y += 16


# ── Self-play env factory ────────────────────────────────────────────────

def make_selfplay_env(rules, selfplay_opponent, seed=0):
    def _init():
        env = StrikeForceEnv(
            rules=rules,
            agent_faction=Faction.SOVIET,
            opponent=selfplay_opponent,
        )
        env.reset(seed=seed)
        return env
    return _init


# ── Main loop ────────────────────────────────────────────────────────────

def _make_model(env, steps_per_batch):
    """Create a fresh MaskablePPO with StrikeForce architecture."""
    import torch
    from strikeforce.training.feature_extractor import StrikeForceExtractor
    policy_kwargs = dict(
        features_extractor_class=StrikeForceExtractor,
        features_extractor_kwargs=dict(features_dim=320),
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
        activation_fn=torch.nn.ReLU,
    )
    return MaskablePPO(
        "MultiInputPolicy", env,
        learning_rate=3e-4, n_steps=steps_per_batch, batch_size=64,
        n_epochs=10, gamma=0.99, ent_coef=0.01, verbose=0,
        policy_kwargs=policy_kwargs,
    )


def run_training_viewer(
    rules: RuleSet,
    steps_per_batch: int = 2048,
    total_timesteps: int = 100_000,
    model_path: str | None = None,
    speed_idx: int = 1,
    dual_mode: bool = False,
    soviet_model_path: str | None = None,
    us_model_path: str | None = None,
    show_every: int = 1,
) -> None:
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    caption = "Strike Force One - Dual Self-Play" if dual_mode else "Strike Force One - Self-Play Training"
    pygame.display.set_caption(caption)
    clock = pygame.time.Clock()

    board_w = SCREEN_WIDTH - LOG_WIDTH
    renderer = HexRenderer(board_w, SCREEN_HEIGHT)
    renderer.init_fonts()

    metrics = MetricsHistory()
    heatmap_accum = HeatmapAccumulator(max_episodes=50)
    stats = {
        "timesteps": 0, "batch": 0,
        "total_batches": total_timesteps // steps_per_batch,
        "total_steps": total_timesteps,
        "games": 0, "wins": 0, "losses": 0, "draws": 0,
        "train_wins": 0, "train_losses": 0, "train_draws": 0,
        "phase": "starting",
        "heatmap_mode": HEATMAP_ACTION_PROBS,
        "dual_mode": dual_mode,
        "show_every": show_every,
    }
    metrics_callback = MetricsCallback(metrics, stats, heatmap_accum)

    if dual_mode:
        # Dual mode: separate Soviet and US models
        # Soviet trains against frozen US opponent
        us_opponent = SelfPlayOpponent(faction=Faction.US)
        soviet_train_env = DummyVecEnv([make_selfplay_env(rules, us_opponent, seed=42)])
        # US trains against frozen Soviet opponent
        soviet_opponent = SelfPlayOpponent(faction=Faction.SOVIET)
        us_train_env = DummyVecEnv([
            lambda: StrikeForceEnv(rules=rules, agent_faction=Faction.US, opponent=soviet_opponent)
        ])

        if soviet_model_path and os.path.exists(soviet_model_path):
            soviet_model = MaskablePPO.load(soviet_model_path, env=soviet_train_env)
        else:
            soviet_model = _make_model(soviet_train_env, steps_per_batch)

        if us_model_path and os.path.exists(us_model_path):
            us_model = MaskablePPO.load(us_model_path, env=us_train_env)
        else:
            us_model = _make_model(us_train_env, steps_per_batch)

        us_opponent.set_model(us_model)
        soviet_opponent.set_model(soviet_model)

        # For demos: soviet_model plays Soviet, us_model plays US
        model = soviet_model  # primary reference for saves
    else:
        # Single model self-play
        selfplay_opponent = SelfPlayOpponent(faction=Faction.US)
        train_env = DummyVecEnv([make_selfplay_env(rules, selfplay_opponent, seed=42)])

        if model_path and os.path.exists(model_path):
            model = MaskablePPO.load(model_path, env=train_env)
        else:
            model = _make_model(train_env, steps_per_batch)

        selfplay_opponent.set_model(model)

    # Demo state
    demo_engine: GameEngine | None = None
    demo_opponent = SelfPlayOpponent(faction=Faction.US)
    if dual_mode:
        demo_opponent.set_model(us_model)
    else:
        demo_opponent.set_model(model)

    current_speed = speed_idx
    last_action_time = time.time()
    hex_probs: dict[Hex, float] = {}
    pass_prob = 0.0
    current_faction_probs: Faction | None = None
    paused = False
    training_done = False
    batch_ready = threading.Event()

    def train_batches(n_batches: int):
        try:
            for i in range(n_batches):
                if dual_mode:
                    # Train Soviet batch
                    soviet_model.learn(
                        total_timesteps=steps_per_batch,
                        reset_num_timesteps=False,
                        progress_bar=False,
                        callback=[metrics_callback],
                    )
                    # Train US batch
                    us_model.learn(
                        total_timesteps=steps_per_batch,
                        reset_num_timesteps=False,
                        progress_bar=False,
                        callback=[],
                    )
                    # Update frozen opponents
                    us_opponent.set_model(us_model)
                    soviet_opponent.set_model(soviet_model)
                    demo_opponent.set_model(us_model)
                else:
                    model.learn(
                        total_timesteps=steps_per_batch,
                        reset_num_timesteps=False,
                        progress_bar=False,
                        callback=[metrics_callback],
                    )
                    selfplay_opponent.set_model(model)
                    demo_opponent.set_model(model)

                stats["timesteps"] += steps_per_batch
                stats["batch"] += 1

                ent = 0.0
                m = soviet_model if dual_mode else model
                if hasattr(m, 'logger') and m.logger is not None:
                    nv = getattr(m.logger, 'name_to_value', {})
                    ent = abs(nv.get('train/entropy_loss', 0.0))
                metrics.record_batch(stats["timesteps"], entropy=ent)

                if stats["timesteps"] >= total_timesteps:
                    break
        except Exception as e:
            print(f"Training error: {e}")
        finally:
            batch_ready.set()

    def start_demo():
        nonlocal demo_engine, hex_probs, pass_prob, current_faction_probs, last_action_time
        demo_engine = GameEngine.new_game(rules)
        hex_probs = {}
        pass_prob = 0.0
        current_faction_probs = None
        last_action_time = time.time()

    def model_action(engine, faction):
        """Both sides use the model. In dual mode, each faction uses its own model."""
        obs = encode_observation(engine, faction)
        mask = get_action_mask(engine)

        if dual_mode:
            m = soviet_model if faction == Faction.SOVIET else us_model
        else:
            m = model if faction == Faction.SOVIET else (demo_opponent._model or model)
        action_idx, _ = m.predict(obs, deterministic=False, action_masks=mask)
        action = decode_action(int(action_idx), engine)
        legal = engine.get_legal_actions()
        if action not in legal:
            action = PassAction()

        metrics.record_action(isinstance(action, PassAction))

        try:
            hp, pp = get_model_action_probs(m, engine, faction)
        except Exception:
            hp, pp = {}, 0.0

        return action, hp, pp

    start_demo()
    stats["phase"] = "demo"

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_UP, pygame.K_RIGHT):
                    current_speed = min(current_speed + 1, len(SPEED_PRESETS) - 1)
                elif event.key in (pygame.K_DOWN, pygame.K_LEFT):
                    current_speed = max(current_speed - 1, 0)
                elif event.key == pygame.K_s:
                    os.makedirs("checkpoints", exist_ok=True)
                    if dual_mode:
                        soviet_model.save("checkpoints/soviet_model")
                        us_model.save("checkpoints/us_model")
                        print("Saved soviet_model and us_model")
                    else:
                        model.save("checkpoints/manual_save")
                        print("Saved to checkpoints/manual_save")
                elif event.key == pygame.K_h:
                    # Toggle heatmap mode
                    stats["heatmap_mode"] = (stats["heatmap_mode"] + 1) % len(HEATMAP_MODE_NAMES)

        speed_name, delay = SPEED_PRESETS[current_speed]
        now = time.time()

        # ── State machine ──
        if stats["phase"] in ("demo", "complete") and demo_engine is not None:
            if not paused and not demo_engine.game_over and (now - last_action_time) >= delay:
                faction = demo_engine.phase.faction
                legal = demo_engine.get_legal_actions()
                if legal:
                    action, hex_probs, pass_prob = model_action(demo_engine, faction)
                    current_faction_probs = faction
                    demo_engine.apply_action(action)
                else:
                    demo_engine.apply_action(PassAction())
                    hex_probs, pass_prob = {}, 0.0
                last_action_time = now

            if demo_engine.game_over and (now - last_action_time) >= max(delay, 1.0):
                if demo_engine.winner == Faction.SOVIET:
                    stats["wins"] += 1
                elif demo_engine.winner == Faction.US:
                    stats["losses"] += 1
                else:
                    stats["draws"] += 1
                stats["games"] += 1

                if not training_done:
                    stats["phase"] = "training"
                    batch_ready.clear()
                    threading.Thread(target=train_batches, args=(show_every,), daemon=True).start()
                else:
                    start_demo()
                    stats["phase"] = "complete"

        elif stats["phase"] == "training":
            if batch_ready.is_set():
                if stats["timesteps"] >= total_timesteps:
                    training_done = True
                    os.makedirs("checkpoints", exist_ok=True)
                    if dual_mode:
                        soviet_model.save("checkpoints/soviet_model")
                        us_model.save("checkpoints/us_model")
                        print("Training complete! Saved soviet_model and us_model")
                    else:
                        model.save("checkpoints/final_model")
                        print("Training complete! Saved to checkpoints/final_model")
                start_demo()
                stats["phase"] = "complete" if training_done else "demo"

        # ── Draw ──
        screen.fill(CHART_BG)

        if demo_engine:
            renderer.draw(
                surface=screen, engine=demo_engine,
                selected_unit=None, highlighted_hexes={},
                pending_attackers=set(), pending_target=None,
            )

            hm_mode = stats["heatmap_mode"]
            if hm_mode == HEATMAP_ACTION_PROBS:
                # Show action probability heatmap for whichever side just moved
                if hex_probs and current_faction_probs:
                    draw_action_probs(screen, renderer, hex_probs, pass_prob, current_faction_probs)
            elif hm_mode == HEATMAP_POSITION:
                draw_training_heatmap(
                    screen, renderer, heatmap_accum.position_heatmap,
                    color_base=(80, 220, 120),
                )
            elif hm_mode == HEATMAP_ATTACK:
                draw_training_heatmap(
                    screen, renderer, heatmap_accum.attack_heatmap,
                    color_base=(255, 80, 80),
                )

        # Right panel
        panel_x = board_w
        panel_w = LOG_WIDTH
        pygame.draw.rect(screen, CHART_BG, (panel_x, 0, panel_w, SCREEN_HEIGHT))
        pygame.draw.line(screen, (60, 60, 60), (panel_x, 0), (panel_x, SCREEN_HEIGHT), 2)

        draw_training_stats(screen, stats, panel_x, 8, panel_w)

        chart_top = 200
        chart_area = pygame.Rect(panel_x, chart_top, panel_w, SCREEN_HEIGHT - HUD_HEIGHT - chart_top)
        if chart_area.height > 100:
            draw_charts_panel(screen, metrics, chart_area)

        # Overlay
        of = pygame.font.SysFont("monospace", 13)
        oy = 5
        for t in [f"Speed: {speed_name} (arrows)  {'PAUSED' if paused else ''}", "S=save Q=quit SPACE=pause H=heatmap"]:
            screen.blit(of.render(t, True, (180, 180, 180), (30, 34, 42)), (5, oy))
            oy += 16

        pygame.display.flip()
        clock.tick(60)

    if dual_mode:
        soviet_train_env.close()
        us_train_env.close()
    else:
        train_env.close()
    pygame.quit()

    if stats["games"] > 0:
        print(f"\nDemo: {stats['wins']}W/{stats['losses']}L/{stats['draws']}D "
              f"({stats['wins']/stats['games']:.0%}) over {stats['games']} games")


def main():
    parser = argparse.ArgumentParser(description="Self-play training with live visualization")
    parser.add_argument("--rules", choices=["basic", "advanced", "expert"], default="basic")
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--model", type=str, default=None, help="Resume from model")
    parser.add_argument("--speed", type=int, default=1, choices=range(5))
    parser.add_argument("--show-every", type=int, default=1,
                        help="Training batches between demo games (default: 1)")
    args = parser.parse_args()

    rules = {"basic": RuleSet.basic, "advanced": RuleSet.advanced, "expert": RuleSet.expert}[args.rules]()
    run_training_viewer(rules=rules, steps_per_batch=args.batch,
                        total_timesteps=args.timesteps, model_path=args.model,
                        speed_idx=args.speed, show_every=args.show_every)


if __name__ == "__main__":
    main()
