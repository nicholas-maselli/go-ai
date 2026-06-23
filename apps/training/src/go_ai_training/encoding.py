from __future__ import annotations

from dataclasses import dataclass

import torch

from go_ai.game import GameState, Move, Stone


@dataclass(frozen=True, slots=True)
class EncodedPosition:
    """Tensor representation of a Go position plus its legal-move mask."""

    planes: torch.Tensor
    legal_move_mask: torch.Tensor


def move_to_index(move: Move, size: int) -> int:
    """Map a move to a flat policy index, reserving the last index for pass."""

    if move.is_pass:
        return size * size
    return (move.row * size) + move.col


def index_to_move(index: int, size: int) -> Move:
    """Convert a flat policy index back to a board move."""

    if index == size * size:
        return Move.pass_turn()
    row, col = divmod(index, size)
    return Move(row=row, col=col)


class GoBoardEncoder:
    """Encode `GameState` objects into tensors for neural networks.

    The first version keeps the representation deliberately small and readable:

    - plane 0: current player's stones
    - plane 1: opponent stones
    - plane 2: empty intersections
    - plane 3: all ones if black is to play, else zeros
    - plane 4: all ones if white is to play, else zeros
    - plane 5: last move marker
    """

    num_planes = 6

    def encode(self, game: GameState) -> EncodedPosition:
        size = game.size
        planes = torch.zeros((self.num_planes, size, size), dtype=torch.float32)

        current = game.next_player
        opponent = current.opponent

        for row in range(size):
            for col in range(size):
                stone = game.board[row][col]
                if stone == current:
                    planes[0, row, col] = 1.0
                elif stone == opponent:
                    planes[1, row, col] = 1.0
                else:
                    planes[2, row, col] = 1.0

        if current == Stone.BLACK:
            planes[3].fill_(1.0)
        elif current == Stone.WHITE:
            planes[4].fill_(1.0)

        if game.last_move is not None and not game.last_move.is_pass:
            planes[5, game.last_move.row, game.last_move.col] = 1.0

        legal_move_mask = self.legal_move_mask(game)
        return EncodedPosition(planes=planes, legal_move_mask=legal_move_mask)

    def legal_move_mask(self, game: GameState) -> torch.Tensor:
        size = game.size
        mask = torch.zeros(size * size + 1, dtype=torch.bool)
        for move in game.legal_moves(include_pass=True):
            mask[move_to_index(move, size)] = True
        return mask


__all__ = [
    "EncodedPosition",
    "GoBoardEncoder",
    "index_to_move",
    "move_to_index",
]

