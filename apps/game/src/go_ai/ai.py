from __future__ import annotations

from dataclasses import dataclass

from .game import GameState, Move, Stone


@dataclass(slots=True)
class GoAiPlayer:
    """A lightweight heuristic AI for local play."""

    color: Stone

    def select_move(self, game: GameState) -> Move:
        legal_moves = game.legal_moves(include_pass=False)
        if not legal_moves:
            return Move.pass_turn()

        current_eval = self._evaluate(game)
        best_move = Move.pass_turn()
        best_score = float("-inf")

        for move in legal_moves:
            simulated = game.clone()
            before_captures = simulated.captures[self.color]
            simulated.play_move(move.row, move.col)
            capture_gain = simulated.captures[self.color] - before_captures
            own_liberties = simulated.group_liberties_at(move.row, move.col)
            center_bias = self._center_bias(game.size, move.row, move.col)
            score = (
                self._evaluate(simulated)
                + capture_gain * 3.5
                + own_liberties * 0.2
                + center_bias
            )
            if score > best_score:
                best_score = score
                best_move = move

        if best_score < current_eval - 3.0 and game.move_count > game.size * game.size * 0.7:
            return Move.pass_turn()

        return best_move

    def _evaluate(self, game: GameState) -> float:
        score = game.score_game()
        my_area = score.area_for(self.color)
        opponent_area = score.area_for(self.color.opponent)
        capture_margin = game.captures[self.color] - game.captures[self.color.opponent]
        liberty_margin = game.total_liberties(self.color) - game.total_liberties(self.color.opponent)
        return (my_area - opponent_area) + (capture_margin * 1.4) + (liberty_margin * 0.08)

    @staticmethod
    def _center_bias(size: int, row: int, col: int) -> float:
        center = (size - 1) / 2
        distance = abs(row - center) + abs(col - center)
        return max(0.0, (size - distance) * 0.04)

