import unittest

import torch

from go_ai.game import GameState
from go_ai_training.encoding import GoBoardEncoder
from go_ai_training.model import TinyPolicyNetwork, masked_policy_logits


class TinyPolicyNetworkTests(unittest.TestCase):
    def test_model_output_shape_matches_board_size(self) -> None:
        encoder = GoBoardEncoder()
        model = TinyPolicyNetwork(input_planes=encoder.num_planes)
        game = GameState(size=13)
        encoded = encoder.encode(game)

        logits = model(encoded.planes.unsqueeze(0))

        self.assertEqual(tuple(logits.shape), (1, 170))

    def test_illegal_moves_are_suppressed(self) -> None:
        encoder = GoBoardEncoder()
        model = TinyPolicyNetwork(input_planes=encoder.num_planes)
        game = GameState(size=9)
        game.play_move(0, 0)
        encoded = encoder.encode(game)

        logits = model(encoded.planes.unsqueeze(0))
        masked = masked_policy_logits(logits, encoded.legal_move_mask)

        self.assertLess(masked[0, 0].item(), -1e8)
        self.assertTrue(torch.isfinite(masked[0, -1]))


if __name__ == "__main__":
    unittest.main()
