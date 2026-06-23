import tempfile
import unittest
from pathlib import Path

from go_ai_training.data import load_policy_dataset, save_policy_dataset
from go_ai_training.generate_dataset import generate_policy_dataset


class PolicyDataPipelineTests(unittest.TestCase):
    def test_generate_policy_dataset_returns_expected_shapes(self) -> None:
        bundle = generate_policy_dataset(
            board_size=9,
            num_examples=16,
            opening_random_moves=2,
            seed=11,
        )

        self.assertEqual(tuple(bundle.planes.shape), (16, 6, 9, 9))
        self.assertEqual(tuple(bundle.legal_move_masks.shape), (16, 82))
        self.assertEqual(tuple(bundle.targets.shape), (16,))

    def test_save_and_load_round_trip(self) -> None:
        bundle = generate_policy_dataset(
            board_size=9,
            num_examples=8,
            opening_random_moves=1,
            seed=3,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "policy_data.npz"
            save_policy_dataset(path, bundle)
            reloaded = load_policy_dataset(path)

        self.assertEqual(tuple(reloaded.planes.shape), tuple(bundle.planes.shape))
        self.assertEqual(tuple(reloaded.legal_move_masks.shape), tuple(bundle.legal_move_masks.shape))
        self.assertEqual(tuple(reloaded.targets.shape), tuple(bundle.targets.shape))


if __name__ == "__main__":
    unittest.main()
