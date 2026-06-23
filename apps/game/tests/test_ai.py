import unittest

from go_ai.ai import GoAiPlayer
from go_ai.game import GameState, Stone


class GoAiTests(unittest.TestCase):
    def test_ai_returns_legal_move(self) -> None:
        game = GameState(size=9)
        ai = GoAiPlayer(color=Stone.BLACK)

        move = ai.select_move(game)

        self.assertTrue(move.is_pass or game.is_legal_move(move.row, move.col))


if __name__ == "__main__":
    unittest.main()

