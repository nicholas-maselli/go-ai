from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import random

import torch

from go_ai.ai import GoAiPlayer
from go_ai.game import GameState, Stone

from .data import PolicyDatasetBundle, save_policy_dataset
from .encoding import GoBoardEncoder, move_to_index


TRAINING_APP_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = TRAINING_APP_ROOT / "data" / "generated" / "heuristic_policy_9x9_256.npz"


@dataclass(slots=True)
class PolicyExampleBuffer:
    planes: list[torch.Tensor]
    legal_masks: list[torch.Tensor]
    targets: list[int]

    def __init__(self) -> None:
        self.planes = []
        self.legal_masks = []
        self.targets = []

    def append(self, planes: torch.Tensor, legal_mask: torch.Tensor, target: int) -> None:
        self.planes.append(planes)
        self.legal_masks.append(legal_mask)
        self.targets.append(target)

    def to_bundle(self, board_size: int, num_planes: int) -> PolicyDatasetBundle:
        if not self.planes:
            raise ValueError("No policy examples were generated.")
        return PolicyDatasetBundle(
            planes=torch.stack(self.planes),
            legal_move_masks=torch.stack(self.legal_masks),
            targets=torch.tensor(self.targets, dtype=torch.long),
            board_size=board_size,
            num_planes=num_planes,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate heuristic Go policy data.")
    parser.add_argument("--board-size", type=int, default=9, choices=[9, 13, 19])
    parser.add_argument("--num-examples", type=int, default=256)
    parser.add_argument("--opening-random-moves", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_PATH)
    return parser


def play_random_opening(game: GameState, rng: random.Random, num_moves: int) -> None:
    for _ in range(num_moves):
        legal_moves = game.legal_moves(include_pass=False)
        if not legal_moves or game.game_over:
            return
        move = rng.choice(legal_moves)
        game.play_move(move.row, move.col)


def generate_policy_dataset(
    board_size: int,
    num_examples: int,
    opening_random_moves: int,
    seed: int,
) -> PolicyDatasetBundle:
    rng = random.Random(seed)
    encoder = GoBoardEncoder()
    buffer = PolicyExampleBuffer()

    while len(buffer.targets) < num_examples:
        game = GameState(size=board_size)
        play_random_opening(game, rng, opening_random_moves)
        black_ai = GoAiPlayer(color=Stone.BLACK)
        white_ai = GoAiPlayer(color=Stone.WHITE)

        while not game.game_over and len(buffer.targets) < num_examples:
            encoded = encoder.encode(game)
            current_ai = black_ai if game.next_player == Stone.BLACK else white_ai
            selected_move = current_ai.select_move(game)
            target_index = move_to_index(selected_move, board_size)
            buffer.append(encoded.planes, encoded.legal_move_mask, target_index)

            if selected_move.is_pass:
                game.pass_turn()
            else:
                game.play_move(selected_move.row, selected_move.col)

    return buffer.to_bundle(board_size=board_size, num_planes=encoder.num_planes)


def main() -> None:
    args = build_parser().parse_args()
    bundle = generate_policy_dataset(
        board_size=args.board_size,
        num_examples=args.num_examples,
        opening_random_moves=args.opening_random_moves,
        seed=args.seed,
    )
    save_policy_dataset(args.output, bundle)

    print("Generated policy dataset")
    print("========================")
    print(f"Examples: {bundle.num_examples}")
    print(f"Board size: {bundle.board_size}x{bundle.board_size}")
    print(f"Input shape: {tuple(bundle.planes.shape)}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
