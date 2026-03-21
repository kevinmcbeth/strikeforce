"""Custom feature extractor: CNN for board + MLP for units + scalars."""

from __future__ import annotations

import gymnasium
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class StrikeForceExtractor(BaseFeaturesExtractor):
    """Custom feature extractor with spatial CNN for the hex board.

    Architecture:
    - Board (9x8x8): 3-layer CNN → 128-dim
    - Units (20x9): Linear → 128-dim
    - Scalars (turn, phase, vp_soviet, vp_us): concat → 64-dim
    - All branches concatenated → 320-dim output
    """

    def __init__(self, observation_space: gymnasium.spaces.Dict, features_dim: int = 320):
        super().__init__(observation_space, features_dim=features_dim)

        board_shape = observation_space["board"].shape  # (9, 8, 8)
        n_channels = board_shape[-1]  # 8

        # CNN for the board — treats (9, 8) as spatial dims, 8 as channels
        self.board_cnn = nn.Sequential(
            # (batch, 8, 9, 8) → (batch, 32, 9, 8)
            nn.Conv2d(n_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            # (batch, 32, 9, 8) → (batch, 64, 5, 4)
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # (batch, 64, 5, 4) → (batch, 64, 3, 2)
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute CNN output size
        with torch.no_grad():
            dummy = torch.zeros(1, n_channels, board_shape[0], board_shape[1])
            cnn_out_size = self.board_cnn(dummy).shape[1]

        self.board_fc = nn.Sequential(
            nn.Linear(cnn_out_size, 128),
            nn.ReLU(),
        )

        # MLP for units (20 x 9 = 180 flattened)
        units_shape = observation_space["units"].shape  # (20, 9)
        units_flat = units_shape[0] * units_shape[1]
        self.units_mlp = nn.Sequential(
            nn.Linear(units_flat, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        # Scalars: turn(1) + phase(1) + vp_soviet(1) + vp_us(1) = 4
        self.scalar_mlp = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
        )

        # Verify output dimension: 128 + 128 + 64 = 320
        assert features_dim == 128 + 128 + 64

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        # Board: (batch, 9, 8, 8) → permute to (batch, 8, 9, 8) for Conv2d
        board = observations["board"].permute(0, 3, 1, 2)
        board_features = self.board_fc(self.board_cnn(board))

        # Units: (batch, 20, 9) → flatten to (batch, 180)
        units = observations["units"].reshape(observations["units"].shape[0], -1)
        units_features = self.units_mlp(units)

        # Scalars: concat the 4 scalar observations
        scalars = torch.cat([
            observations["turn"],
            observations["phase"],
            observations["vp_soviet"],
            observations["vp_us"],
        ], dim=1)
        scalar_features = self.scalar_mlp(scalars)

        return torch.cat([board_features, units_features, scalar_features], dim=1)
