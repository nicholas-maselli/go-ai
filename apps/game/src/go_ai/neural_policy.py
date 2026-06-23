from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .game import GameState, IllegalMoveError, Move


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_POLICY_CHECKPOINT = REPO_ROOT / "apps" / "training" / "models" / "policy_9x9_tiny.pt"


class AiPlayer(Protocol):
    def select_move(self, game: GameState) -> Move: ...


@dataclass
class NeuralPolicyPlayer:
    """Use a trained policy checkpoint to pick legal Go moves."""

    checkpoint_path: Path = DEFAULT_POLICY_CHECKPOINT

    def __post_init__(self) -> None:
        try:
            import torch
            from go_ai_training.encoding import GoBoardEncoder, index_to_move
            from go_ai_training.model import TinyPolicyNetwork, masked_policy_logits
        except ImportError as exc:
            raise IllegalMoveError(
                "Neural AI is unavailable in this Python environment. "
                "Run the backend with `uv run --project apps/training python -m go_ai.server` "
                "or install the training dependencies."
            ) from exc

        if not self.checkpoint_path.exists():
            raise IllegalMoveError(
                f"Neural AI checkpoint was not found at {self.checkpoint_path}. "
                "Train a model first with `uv run --project apps/training go-ai-train-policy`."
            )

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")

        self._torch = torch
        self._encoder = GoBoardEncoder()
        self._index_to_move = index_to_move
        self._masked_policy_logits = masked_policy_logits
        self.board_size = int(checkpoint["board_size"])
        self.num_planes = int(checkpoint["num_planes"])
        self.model = TinyPolicyNetwork(input_planes=self.num_planes)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def select_move(self, game: GameState) -> Move:
        if game.size != self.board_size:
            raise IllegalMoveError(
                f"Neural AI checkpoint only supports {self.board_size}x{self.board_size}, "
                f"but the current board is {game.size}x{game.size}."
            )

        encoded = self._encoder.encode(game)
        with self._torch.no_grad():
            logits = self.model(encoded.planes.unsqueeze(0))
            masked_logits = self._masked_policy_logits(logits, encoded.legal_move_mask)
            move_index = int(masked_logits.argmax(dim=1).item())
        return self._index_to_move(move_index, game.size)


__all__ = ["AiPlayer", "DEFAULT_POLICY_CHECKPOINT", "NeuralPolicyPlayer"]
