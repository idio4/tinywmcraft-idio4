import unittest
from pathlib import Path

import numpy as np

from craftax.craftax_classic.constants import BlockType as B
from mechanics_eval.scenarios import Engine, catalog
from interaction_finetune import _matched_states, collect_matched_pairs, interaction_loss
from train_model import build_model, load_config


class MatchedInteractionDataTests(unittest.TestCase):
    def test_matched_state_pairs_only_change_target_or_pickaxe(self):
        engine = Engine()
        specs = {spec.name: spec for spec in catalog()}
        for facing in range(1, 5):
            (wood_valid, wood_invalid), target, feature = _matched_states(
                engine, specs, "wood", 101_000_000 + facing, facing)
            self.assertEqual(feature, "adjacent_tree_vs_grass")
            self.assertEqual(int(wood_valid.map[target[0], target[1]]), B.TREE.value)
            self.assertEqual(int(wood_invalid.map[target[0], target[1]]), B.GRASS.value)
            wood_diff = np.asarray(wood_valid.map) != np.asarray(wood_invalid.map)
            self.assertEqual(int(wood_diff.sum()), 1)

            (stone_valid, stone_invalid), stone_target, feature = _matched_states(
                engine, specs, "stone", 101_000_000 + facing, facing)
            self.assertEqual(feature, "wood_pickaxe_presence")
            self.assertEqual(int(stone_valid.map[stone_target[0], stone_target[1]]), B.STONE.value)
            self.assertTrue(np.array_equal(np.asarray(stone_valid.map), np.asarray(stone_invalid.map)))
            self.assertEqual(int(stone_valid.inventory.wood_pickaxe), 1)
            self.assertEqual(int(stone_invalid.inventory.wood_pickaxe), 0)

    def test_effect_loss_has_gradients_and_does_not_read_clean_targets(self):
        import torch

        cfg = load_config(Path(__file__).parent / "shared_config.json", False)
        torch.manual_seed(7102)
        context = torch.randn(1, 2, 2, cfg["latent_dim"])
        target = torch.randn(1, 2, 17, cfg["planning_horizon"], cfg["latent_dim"])
        for model_name in ("lewm", "flow_jepa"):
            model = build_model(model_name, cfg).eval()
            loss, parts = interaction_loss(model, model_name, context, target, 7103)
            trainable = [p for p in model.parameters() if p.requires_grad]
            grads = torch.autograd.grad(loss, trainable, allow_unused=True)
            grad_norm = sum(float(g.square().sum()) for g in grads if g is not None) ** 0.5
            self.assertGreater(grad_norm, 0.0)

            changed_target = target.clone()
            changed_target[:, :, 5, 0] += 10.0
            with torch.no_grad():
                _, changed_parts = interaction_loss(model, model_name, context, changed_target, 7103)
            self.assertTrue(torch.equal(parts["predicted_delta"].detach(), changed_parts["predicted_delta"]))
            self.assertFalse(torch.equal(parts["actual_delta"].detach(), changed_parts["actual_delta"]))

    def test_collected_twins_have_balanced_success_and_failed_do(self):
        contexts, branches, labels, records, report = collect_matched_pairs(2, 101_000_000)
        self.assertEqual(contexts.shape, (4, 2, 2, 63, 63, 3))
        self.assertEqual(branches.shape, (4, 2, 17, 8, 63, 63, 3))
        self.assertEqual(labels.shape, (4, 2, 17, 2))
        for pair, record in enumerate(records):
            goal_col = 0 if record["goal"] == "wood" else 1
            self.assertEqual(labels[pair, 0, 5, goal_col], 1)
            self.assertEqual(labels[pair, 1, 5, goal_col], 0)
            self.assertEqual(record["facing"], 1 + (pair % 2))
        self.assertEqual(report["goals"]["wood"]["success_do"], 2)
        self.assertEqual(report["goals"]["wood"]["failed_do"], 0)
        self.assertEqual(report["goals"]["stone"]["success_do"], 2)
        self.assertEqual(report["goals"]["stone"]["failed_do"], 0)


if __name__ == "__main__":
    unittest.main()
