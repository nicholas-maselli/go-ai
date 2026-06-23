from __future__ import annotations

import torch

from go_ai.game import GameState, Move

from .encoding import GoBoardEncoder, index_to_move
from .model import TinyPolicyNetwork, masked_policy_logits


def format_move(move: Move) -> str:
    if move.is_pass:
        return "pass"
    return f"row={move.row + 1}, col={move.col + 1}"


def sample_game() -> GameState:
    game = GameState(size=9)
    scripted_moves = [
        (2, 2),
        (4, 4),
        (2, 3),
        (4, 5),
        (3, 2),
        (5, 4),
        (3, 3),
        (5, 5),
    ]
    for row, col in scripted_moves:
        game.play_move(row, col)
    return game


def main() -> None:
    torch.manual_seed(7)

    game = sample_game()
    encoder = GoBoardEncoder()
    encoded = encoder.encode(game)

    model = TinyPolicyNetwork(input_planes=encoder.num_planes)
    model.eval()

    with torch.no_grad():
        input_batch = encoded.planes.unsqueeze(0)
        logits = model(input_batch)
        masked_logits = masked_policy_logits(logits, encoded.legal_move_mask)
        probabilities = torch.softmax(masked_logits, dim=1).squeeze(0)
        top_values, top_indices = torch.topk(probabilities, k=5)

    print("Go AI Policy Demo")
    print("=================")
    print(f"Board size: {game.size}x{game.size}")
    print(f"Next player: {game.next_player.label}")
    print(f"Input tensor shape: {tuple(encoded.planes.shape)}")
    print(f"Policy output shape: {tuple(logits.shape)}")
    print()
    print("Top predicted moves:")
    for rank, (probability, move_index) in enumerate(zip(top_values.tolist(), top_indices.tolist()), start=1):
        move = index_to_move(move_index, game.size)
        print(f"{rank}. {format_move(move)} -> {probability:.4f}")


if __name__ == "__main__":
    main()

