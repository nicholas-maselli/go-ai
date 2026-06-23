from __future__ import annotations

import torch
from torch import nn


class TinyPolicyNetwork(nn.Module):
    """A very small CNN that scores Go moves.

    This is intentionally not a strong model. It is the smallest practical
    starting point for learning how a Go board can flow through a neural
    network.
    """

    def __init__(self, input_planes: int = 6, hidden_channels: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(input_planes, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.board_head = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        self.pass_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.trunk(x)
        board_logits = self.board_head(features).flatten(start_dim=1)
        pass_logit = self.pass_head(features)
        return torch.cat((board_logits, pass_logit), dim=1)


def masked_policy_logits(logits: torch.Tensor, legal_move_mask: torch.Tensor) -> torch.Tensor:
    """Replace illegal moves with a very negative score before softmax."""

    if legal_move_mask.ndim == 1:
        legal_move_mask = legal_move_mask.unsqueeze(0)
    if logits.shape != legal_move_mask.shape:
        raise ValueError("Logits and legal move mask must have the same shape.")

    illegal_fill = torch.full_like(logits, -1e9)
    return torch.where(legal_move_mask, logits, illegal_fill)


__all__ = ["TinyPolicyNetwork", "masked_policy_logits"]

