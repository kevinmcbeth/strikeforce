"""Seaborn/matplotlib plot generation for TensorBoard image logging."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from strikeforce.core.hex_grid import COLS, ROWS


def figure_to_numpy(fig: plt.Figure) -> np.ndarray:
    """Convert a matplotlib figure to a numpy array (HWC, uint8)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    from PIL import Image
    img = Image.open(buf).convert("RGB")
    arr = np.array(img)
    buf.close()
    return arr


def plot_position_heatmap(heatmap_array: np.ndarray) -> plt.Figure:
    """Seaborn heatmap of unit positions on the 9x8 grid."""
    fig, ax = plt.subplots(figsize=(6, 5))
    # Transpose so rows are y-axis, cols are x-axis
    data = heatmap_array.T
    sns.heatmap(
        data, ax=ax, cmap="YlOrRd", annot=False,
        xticklabels=range(COLS), yticklabels=range(ROWS),
        cbar_kws={"label": "Unit density"},
    )
    ax.set_title("Unit Position Heatmap")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.invert_yaxis()
    plt.tight_layout()
    return fig


def plot_attack_heatmap(heatmap_array: np.ndarray) -> plt.Figure:
    """Seaborn heatmap of where combats happen on the 9x8 grid."""
    fig, ax = plt.subplots(figsize=(6, 5))
    data = heatmap_array.T
    sns.heatmap(
        data, ax=ax, cmap="Reds", annot=False,
        xticklabels=range(COLS), yticklabels=range(ROWS),
        cbar_kws={"label": "Combat frequency"},
    )
    ax.set_title("Combat Location Heatmap")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.invert_yaxis()
    plt.tight_layout()
    return fig


def plot_combat_outcomes(results_history: dict[str, list[float]]) -> plt.Figure:
    """Stacked area chart of combat result distribution over time."""
    fig, ax = plt.subplots(figsize=(7, 4))
    result_names = ["DE", "AE", "EX", "DR", "AR", "NE"]
    colors = ["#d62728", "#ff7f0e", "#9467bd", "#2ca02c", "#1f77b4", "#7f7f7f"]

    episodes = range(len(next(iter(results_history.values()))))
    bottom = np.zeros(len(episodes))

    for name, color in zip(result_names, colors):
        values = np.array(results_history.get(name, [0.0] * len(episodes)))
        ax.fill_between(episodes, bottom, bottom + values, label=name, color=color, alpha=0.7)
        bottom += values

    ax.set_title("Combat Outcome Distribution")
    ax.set_xlabel("Episode (rolling window)")
    ax.set_ylabel("Proportion")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    return fig


def plot_game_length_distribution(lengths: list[int]) -> plt.Figure:
    """Histogram of game lengths."""
    fig, ax = plt.subplots(figsize=(6, 4))
    if lengths:
        sns.histplot(lengths, ax=ax, bins=range(1, max(lengths) + 2), color="#1f77b4")
    ax.set_title("Game Length Distribution")
    ax.set_xlabel("Turns")
    ax.set_ylabel("Count")
    plt.tight_layout()
    return fig


def plot_town_control_timeline(
    soviet_towns: list[float], us_towns: list[float],
) -> plt.Figure:
    """Line chart of average towns held over episodes."""
    fig, ax = plt.subplots(figsize=(6, 4))
    episodes = range(len(soviet_towns))
    ax.plot(episodes, soviet_towns, color="#d62728", label="Soviet", linewidth=1.5)
    ax.plot(episodes, us_towns, color="#1f77b4", label="US", linewidth=1.5)
    ax.set_title("Average Town Control")
    ax.set_xlabel("Episode (rolling window)")
    ax.set_ylabel("Towns held")
    ax.set_ylim(0, 3.5)
    ax.legend()
    plt.tight_layout()
    return fig


def plot_elo_curve(timesteps: list[int], ratings: list[float]) -> plt.Figure:
    """Elo rating progression over training timesteps."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(timesteps, ratings, color="#2ca02c", linewidth=2)
    ax.axhline(y=1500, color="gray", linestyle="--", alpha=0.5, label="Baseline (1500)")
    ax.set_title("Elo Rating Progression")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Elo Rating")
    ax.legend()
    plt.tight_layout()
    return fig
