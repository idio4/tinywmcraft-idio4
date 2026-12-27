import unittest

import numpy as np
import torch

from goal_heads import episode_split, metrics, rollout_action_windows


class GoalHeadTests(unittest.TestCase):
    def test_rollout_action_alignment_tracks_context_and_future(self):
        actions = np.arange(11, 20)
        lewm, flow = rollout_action_windows(actions, history_size=2, horizon=8)
        self.assertEqual(lewm[0].tolist(), [11, 12])
        self.assertEqual(lewm[1].tolist(), [12, 13])
        self.assertEqual(lewm[-1].tolist(), [18, 19])
        self.assertEqual(flow.tolist(), list(range(12, 20)))

    def test_episode_split_is_deterministic_and_stratified(self):
        goals = np.array([0] * 10 + [1] * 10)
        train, val = episode_split(goals, seed=3, val_fraction=.2)
        train2, val2 = episode_split(goals, seed=3, val_fraction=.2)
        self.assertTrue(np.array_equal(train, train2))
        self.assertTrue(np.array_equal(val, val2))
        self.assertFalse(set(train) & set(val))
        self.assertEqual(set(train) | set(val), set(range(len(goals))))
        self.assertEqual(set(goals[val]), {0, 1})

    def test_metrics_use_both_inventory_targets(self):
        logits = torch.tensor([[2., -2.], [-1., 1.]])
        targets = torch.tensor([[1., 0.], [0., 1.]])
        result = metrics(logits, targets)
        self.assertEqual(result["accuracy"], 1.)
        self.assertEqual(result["wood_accuracy"], 1.)
        self.assertEqual(result["stone_accuracy"], 1.)
        self.assertEqual(result["wood_positive_recall"], 1.)
        self.assertEqual(result["wood_negative_recall"], 1.)
        self.assertEqual(result["wood_positive_count"], 1)
        self.assertEqual(result["stone_negative_count"], 1)


if __name__ == "__main__":
    unittest.main()
