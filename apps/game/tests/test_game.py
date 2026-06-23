import unittest

from go_ai.game import GameState, IllegalMoveError, Stone


class GameStateTests(unittest.TestCase):
    def test_single_stone_capture(self) -> None:
        game = GameState(size=9)
        game.play_move(1, 0)  # B
        game.play_move(1, 1)  # W
        game.play_move(0, 1)  # B
        game.play_move(5, 5)  # W
        game.play_move(1, 2)  # B
        game.play_move(6, 6)  # W
        game.play_move(2, 1)  # B captures

        self.assertEqual(game.board[1][1], Stone.EMPTY)
        self.assertEqual(game.captures[Stone.BLACK], 1)

    def test_suicide_move_is_rejected(self) -> None:
        game = GameState(size=9)
        game.play_move(0, 1)  # B
        game.play_move(4, 4)  # W
        game.play_move(1, 0)  # B
        game.play_move(5, 5)  # W
        game.play_move(1, 2)  # B
        game.play_move(6, 6)  # W
        game.play_move(2, 1)  # B

        with self.assertRaises(IllegalMoveError):
            game.play_move(1, 1)

    def test_ko_is_rejected(self) -> None:
        game = GameState(size=9)
        before_capture = [[Stone.EMPTY for _ in range(game.size)] for _ in range(game.size)]
        before_capture[0][1] = Stone.BLACK
        before_capture[1][0] = Stone.BLACK
        before_capture[2][1] = Stone.BLACK
        before_capture[1][1] = Stone.WHITE
        before_capture[0][2] = Stone.WHITE
        before_capture[2][2] = Stone.WHITE
        before_capture[1][3] = Stone.WHITE

        after_capture = [row[:] for row in before_capture]
        after_capture[1][1] = Stone.EMPTY
        after_capture[1][2] = Stone.BLACK

        game.board = after_capture
        game.next_player = Stone.WHITE
        game.history = [
            tuple(tuple(int(cell) for cell in row) for row in before_capture),
            tuple(tuple(int(cell) for cell in row) for row in after_capture),
        ]

        with self.assertRaises(IllegalMoveError):
            game.play_move(1, 1)

    def test_two_passes_end_the_game(self) -> None:
        game = GameState(size=9)
        game.pass_turn()
        game.pass_turn()

        self.assertTrue(game.game_over)
        self.assertEqual(game.consecutive_passes, 2)


if __name__ == "__main__":
    unittest.main()
