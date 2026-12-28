import tempfile
import unittest
from pathlib import Path

import numpy as np

from collect_labeled import collect


class LabeledCollectionTests(unittest.TestCase):
    def test_collection_has_aligned_wood_and_stone_event_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "labels.npz"
            report = collect(path, episodes=4, frames_per_episode=40, seed=61023)
            self.assertEqual(report["frames"], 160)
            self.assertEqual(report["wood_successful_collection_episodes"], 2)
            self.assertEqual(report["stone_successful_collection_episodes"], 2)
            with np.load(path, allow_pickle=False) as data:
                names = data["inventory_names"].tolist()
                for episode, item in ((0, "wood"), (1, "stone"), (2, "wood"), (3, "stone")):
                    event = int(data["event_frame"][episode])
                    self.assertEqual(int(data["actions"][episode, event]), 5)
                    field = names.index(item)
                    self.assertGreater(data["inventory"][episode, event, field],
                                       data["inventory"][episode, event - 1, field])
                    self.assertFalse(data["dones"][episode].any())
                self.assertEqual(data["frames"].shape, (4, 40, 63, 63, 3))
                self.assertEqual(data["health"].shape, (4, 40))
                self.assertEqual(data["achievements"].shape, (4, 40, 22))

    def test_paired_diverse_collection_has_counterfactuals_and_no_split_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "paired.npz"
            report = collect(path, episodes=8, frames_per_episode=40, seed=61023,
                             diverse_background=True)
            self.assertTrue(report["paired_same_tick_do_noop_controls"])
            self.assertEqual(report["event_frame_range"], [2, 2])
            self.assertEqual(report["episode_split_rgb_overlap"]["exact_rgb_overlap_frames"], 0)
            with np.load(path, allow_pickle=False) as data:
                names = data["inventory_names"].tolist()
                for do_ep, noop_ep, item in ((0, 1, "wood"), (2, 3, "stone"),
                                             (4, 5, "wood"), (6, 7, "stone")):
                    self.assertEqual(data["pair_ids"][do_ep], data["pair_ids"][noop_ep])
                    self.assertEqual(data["frames"][do_ep, 0].tolist(), data["frames"][noop_ep, 0].tolist())
                    event = int(data["event_frame"][do_ep])
                    self.assertEqual(data["actions"][do_ep, event], 5)
                    self.assertEqual(data["actions"][noop_ep, event], 0)
                    field = names.index(item)
                    self.assertEqual(data["inventory"][do_ep, event, field], 1)
                    self.assertEqual(data["inventory"][noop_ep, event, field], 0)


if __name__ == "__main__":
    unittest.main()
