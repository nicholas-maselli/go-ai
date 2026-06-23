import unittest

from go_ai.game import GameState
from go_ai_training.encoding import GoBoardEncoder, move_to_index


class GoBoardEncoderTests(unittest.TestCase):
    def test_encode_returns_expected_shape(self) -> None:
        game = GameState(size=9)
        game.play_move(0, 0)
        encoder = GoBoardEncoder()

        encoded = encoder.encode(game)

        self.assertEqual(tuple(encoded.planes.shape), (6, 9, 9))
        self.assertEqual(tuple(encoded.legal_move_mask.shape), (82,))

    def test_legal_move_mask_rejects_occupied_points(self) -> None:
        game = GameState(size=9)
        game.play_move(0, 0)
        encoder = GoBoardEncoder()

        encoded = encoder.encode(game)
        occupied_index = move_to_index(game.last_move, game.size)  # type: ignore[arg-type]

        self.assertFalse(encoded.legal_move_mask[occupied_index].item())
        self.assertTrue(encoded.legal_move_mask[-1].item())


if __name__ == "__main__":
    unittest.main()

