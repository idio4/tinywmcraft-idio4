import json
import unittest
from pathlib import Path

import torch

from experiment_d import (
    _generated_native_batch,
    auxiliary_losses,
    layout_specs,
    load_config,
)
from train_model import build_model


class ExperimentDTests(unittest.TestCase):
    def test_cyclic_assignments_and_split_seed_ranges(self):
        train = layout_specs("train")
        val = layout_specs("val")
        self.assertEqual([row["pair"] for row in train[:6]], ["NE", "ES", "SN"] * 2)
        self.assertEqual([row["pair"] for row in val[:6]], ["NE", "ES", "SN"] * 2)
        self.assertEqual(len(train), 96)
        self.assertEqual(len(val), 24)
        self.assertEqual(len({row["seed"] for row in train + val}), 120)
        self.assertEqual([train[i]["pair"] for i in (0, 32, 64)], ["NE", "SN", "ES"])

    def test_native_batch_repeats_only_a_and_b_for_d1(self):
        context = torch.zeros(1, 4, 2, 128)
        for state in range(4):
            context[:, state] = state + 1
        target = torch.zeros(1, 4, 17, 8, 128)
        flat, actions, _ = _generated_native_batch(context, target, [0, 1, 0, 1])
        self.assertEqual(tuple(flat.shape), (68, 2, 128))
        self.assertEqual(actions.tolist()[:17], list(range(17)))
        self.assertEqual(float(flat[0, 0, 0]), 1.0)
        self.assertEqual(float(flat[17, 0, 0]), 2.0)
        self.assertEqual(float(flat[34, 0, 0]), 1.0)
        self.assertEqual(float(flat[51, 0, 0]), 2.0)

    def test_pair_losses_have_gradients_and_do_not_feed_targets_into_prediction(self):
        cfg = json.loads((Path(__file__).parent / "shared_config.json").read_text())
        torch.manual_seed(9181)
        context = torch.randn(1, 4, 2, cfg["latent_dim"])
        target = torch.randn(1, 4, 17, cfg["planning_horizon"], cfg["latent_dim"])
        for name in ("lewm", "flow_jepa"):
            model = build_model(name, cfg).eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            for module_name in ("action_encoder", "predictor", "pred_proj"):
                module = getattr(model, module_name, None)
                if module is not None:
                    for parameter in module.parameters():
                        parameter.requires_grad_(True)
            ab, _, ab_parts = auxiliary_losses(model, name, context[:, :2], target[:, :2], 991)
            joint_pair, joint, full_parts = auxiliary_losses(model, name, context, target, 991)
            params = [parameter for parameter in model.parameters() if parameter.requires_grad]
            grads = torch.autograd.grad(ab + joint_pair + joint, params, allow_unused=True)
            self.assertTrue(any(g is not None and torch.isfinite(g).all() and g.norm() > 0 for g in grads))
            self.assertEqual(tuple(ab_parts["predicted_effects"].shape), (1, 2, cfg["latent_dim"]))
            self.assertIsNone(ab_parts["cd"])
            self.assertIsNotNone(full_parts["cd"])
            self.assertIsNotNone(joint)
            changed = target.clone()
            changed[:, :, 5, 0] += 5.0
            with torch.no_grad():
                _, _, changed_parts = auxiliary_losses(model, name, context, changed, 991)
            self.assertTrue(torch.equal(full_parts["predicted_effects"].detach(),
                                        changed_parts["predicted_effects"]))
            self.assertFalse(torch.equal(full_parts["actual_effects"].detach(),
                                         changed_parts["actual_effects"]))


if __name__ == "__main__":
    unittest.main()
