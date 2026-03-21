"""Custom feature extractor: CNN for board + MLP for units + scalars."""

from __future__ import annotations

import gymnasium
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from strikeforce.gym_env.observation import NUM_PHASES


class StrikeForceExtractor(BaseFeaturesExtractor):
    """Custom feature extractor with spatial CNN for the hex board.

    Architecture:
    - Board current + previous (9x8x16): 3-layer CNN → 128-dim
    - Units (20x9): Linear → 128-dim
    - Scalars (turn(1) + phase(10 one-hot) + vp(2)): concat → 64-dim
    - All branches concatenated → 320-dim output
    """

    def __init__(self, observation_space: gymnasium.spaces.Dict, features_dim: int = 320):
        super().__init__(observation_space, features_dim=features_dim)

        board_shape = observation_space["board"].shape  # (9, 8, 8)
        n_channels = board_shape[-1]  # 8
        # CNN input: current board + previous board stacked = 16 channels
        cnn_in_channels = n_channels * 2

        # CNN for the board — treats (9, 8) as spatial dims
        self.board_cnn = nn.Sequential(
            nn.Conv2d(cnn_in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute CNN output size
        with torch.no_grad():
            dummy = torch.zeros(1, cnn_in_channels, board_shape[0], board_shape[1])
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

        # Scalars: turn(1) + phase(NUM_PHASES one-hot) + vp_soviet(1) + vp_us(1)
        scalar_dim = 1 + NUM_PHASES + 1 + 1
        self.scalar_mlp = nn.Sequential(
            nn.Linear(scalar_dim, 64),
            nn.ReLU(),
        )

        # Verify output dimension: 128 + 128 + 64 = 320
        assert features_dim == 128 + 128 + 64

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        # Stack current + previous board along channel dim
        # Each is (batch, 9, 8, 8) → permute to (batch, 8, 9, 8), concat → (batch, 16, 9, 8)
        board_cur = observations["board"].permute(0, 3, 1, 2)
        board_prev = observations["prev_board"].permute(0, 3, 1, 2)
        board = torch.cat([board_cur, board_prev], dim=1)
        board_features = self.board_fc(self.board_cnn(board))

        # Units: (batch, 20, 9) → flatten to (batch, 180)
        units = observations["units"].reshape(observations["units"].shape[0], -1)
        units_features = self.units_mlp(units)

        # Scalars: turn(1) + phase(10 one-hot) + vp(2)
        scalars = torch.cat([
            observations["turn"],
            observations["phase"],
            observations["vp_soviet"],
            observations["vp_us"],
        ], dim=1)
        scalar_features = self.scalar_mlp(scalars)

        return torch.cat([board_features, units_features, scalar_features], dim=1)
