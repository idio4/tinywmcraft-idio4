import unittest

import numpy as np

from data import episode_keys, split_episode_keys, split_fingerprint, window_indices


class EpisodeDataTests(unittest.TestCase):
    def test_split_is_deterministic_disjoint_and_episode_level(self):
        ids = np.array([[0, 0], [0, 1], [1, 1], [1, 2]], dtype=np.int32)
        streams = np.array([10, 20])
        keys = episode_keys(ids, streams)
        train, val = split_episode_keys(keys, 0.4, seed=7)
        train2, val2 = split_episode_keys(list(reversed(keys)), 0.4, seed=7)
        self.assertEqual((train, val), (train2, val2))
        self.assertFalse(train & val)
        self.assertEqual(train | val, set(keys))
        self.assertEqual(split_fingerprint(train, val), split_fingerprint(train2, val2))

    def test_windows_never_cross_episode_or_terminal_reset(self):
        ids = np.array([[0], [0], [0], [1], [1], [1]], dtype=np.int32)
        dones = np.zeros_like(ids, dtype=bool)
        trunc = np.zeros_like(dones)
        dones[1, 0] = True
        keys = {(4, 0), (4, 1)}
        windows = window_indices(ids, [4], dones, trunc, keys, transitions=2)
        self.assertEqual(windows, [(0, 3), (0, 4)])
        trunc[4, 0] = True
        self.assertEqual(window_indices(ids, [4], dones, trunc, keys, 2), [])


if __name__ == "__main__":
    unittest.main()
