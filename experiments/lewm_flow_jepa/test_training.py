import tempfile
import unittest
from pathlib import Path

import numpy as np

from train_model import HERE, WindowDataset, load_config


class TrainingWindowTests(unittest.TestCase):
    def test_smoke_flag_applies_small_boolean_override(self):
        cfg = load_config(HERE / "shared_config.json", smoke=True)
        self.assertEqual(cfg["epochs"], 1)
        self.assertEqual(cfg["steps_per_epoch"], 2)
        self.assertEqual(cfg["validation_batches"], 1)

    def test_smoke_fixture_matches_model_specific_training_horizons(self):
        frames = np.zeros((2, 10, 63, 63, 3), dtype=np.uint8)
        actions = np.zeros((2, 9), dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "windows.npz"
            np.savez(
                path,
                train_windows=frames,
                train_window_actions=actions,
                train_episode_keys=np.array([[1, 2], [3, 4]]),
                val_windows=frames,
                val_window_actions=actions,
                val_episode_keys=np.array([[5, 6], [7, 8]]),
            )
            cfg = {"history_size": 2, "planning_horizon": 8}
            lewm_frames, lewm_actions = WindowDataset(path, "lewm", cfg, "train")[0]
            flow_frames, flow_actions = WindowDataset(path, "flow_jepa", cfg, "train")[0]
        self.assertEqual(lewm_frames.shape[0], 3)
        self.assertEqual(lewm_actions.shape[0], 2)
        self.assertEqual(flow_frames.shape[0], 10)
        self.assertEqual(flow_actions.shape[0], 9)


if __name__ == "__main__":
    unittest.main()
