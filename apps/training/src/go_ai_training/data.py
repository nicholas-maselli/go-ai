from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True, slots=True)
class PolicyDatasetBundle:
    """In-memory policy training tensors for one fixed board size."""

    planes: torch.Tensor
    legal_move_masks: torch.Tensor
    targets: torch.Tensor
    board_size: int
    num_planes: int

    def __post_init__(self) -> None:
        num_examples = self.planes.shape[0]
        if self.planes.ndim != 4:
            raise ValueError("planes must have shape (N, C, H, W).")
        if self.legal_move_masks.shape[0] != num_examples:
            raise ValueError("legal_move_masks must have the same batch size as planes.")
        if self.targets.shape[0] != num_examples:
            raise ValueError("targets must have the same batch size as planes.")

    @property
    def num_examples(self) -> int:
        return int(self.planes.shape[0])

    @property
    def action_size(self) -> int:
        return int(self.legal_move_masks.shape[1])


class PolicyTensorDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Torch dataset wrapper around policy tensors."""

    def __init__(self, bundle: PolicyDatasetBundle) -> None:
        self.bundle = bundle

    def __len__(self) -> int:
        return self.bundle.num_examples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.bundle.planes[index],
            self.bundle.legal_move_masks[index],
            self.bundle.targets[index],
        )


def save_policy_dataset(path: Path, bundle: PolicyDatasetBundle) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        planes=bundle.planes.cpu().numpy(),
        legal_move_masks=bundle.legal_move_masks.cpu().numpy(),
        targets=bundle.targets.cpu().numpy(),
        board_size=np.array(bundle.board_size, dtype=np.int64),
        num_planes=np.array(bundle.num_planes, dtype=np.int64),
    )


def load_policy_dataset(path: Path) -> PolicyDatasetBundle:
    with np.load(path) as data:
        planes = torch.tensor(data["planes"], dtype=torch.float32)
        legal_move_masks = torch.tensor(data["legal_move_masks"], dtype=torch.bool)
        targets = torch.tensor(data["targets"], dtype=torch.long)
        board_size = int(data["board_size"].item())
        num_planes = int(data["num_planes"].item())

    return PolicyDatasetBundle(
        planes=planes,
        legal_move_masks=legal_move_masks,
        targets=targets,
        board_size=board_size,
        num_planes=num_planes,
    )


__all__ = [
    "PolicyDatasetBundle",
    "PolicyTensorDataset",
    "load_policy_dataset",
    "save_policy_dataset",
]

