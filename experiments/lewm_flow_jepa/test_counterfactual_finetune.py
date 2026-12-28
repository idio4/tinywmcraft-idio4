import unittest
import json
from pathlib import Path

import torch

from counterfactual_finetune import collect_counterfactuals, losses_for_batch
from train_model import build_model


class CounterfactualFinetuneTests(unittest.TestCase):
    def test_collection_contains_all_actions_and_expected_do_controls(self):
        contexts, branches, labels, records, report = collect_counterfactuals(1, 98000000)
        self.assertEqual(contexts.shape, (4, 2, 63, 63, 3))
        self.assertEqual(branches.shape, (4, 17, 8, 63, 63, 3))
        self.assertEqual([x["facing"] for x in records], [1, 2, 3, 4])
        for i, record in enumerate(records):
            goal_col = 0 if record["goal"] == "wood" else 1
            expected = 1.0 if record["expected_do_success"] else 0.0
            self.assertEqual(labels[i, 5, goal_col], expected)
        self.assertEqual(report["do_successes"]["wood/gather_wood"], 1)
        self.assertEqual(report["do_successes"]["stone/gather_stone_no_tool"], 0)

    def test_native_and_aux_losses_have_gradients_for_both_models(self):
        cfg = json.loads((Path(__file__).parent / "shared_config.json").read_text())
        ctx = torch.randn(2, 2, cfg["latent_dim"])
        target = torch.randn(2, 17, cfg["planning_horizon"], cfg["latent_dim"])
        actions = torch.arange(17).view(1, 17, 1).expand(2, -1, -1)
        for name in ("lewm", "flow_jepa"):
            model = build_model(name, cfg)
            native, auxiliary, predicted_delta, true_delta = losses_for_batch(
                model, name, ctx, target, actions, 118, return_deltas=True)
            params = list(model.predictor.parameters())
            native_grad = torch.autograd.grad(native, params, retain_graph=True, allow_unused=True)
            aux_grad = torch.autograd.grad(auxiliary, params, allow_unused=True)
            self.assertTrue(torch.isfinite(native))
            self.assertTrue(torch.isfinite(auxiliary))
            self.assertTrue(torch.isfinite(predicted_delta).all())
            self.assertGreater(float(torch.linalg.vector_norm(true_delta.detach())), 0.)
            self.assertTrue(any(g is not None and torch.isfinite(g).all() for g in native_grad))
            self.assertTrue(any(g is not None and torch.isfinite(g).all() for g in aux_grad))


if __name__ == "__main__":
    unittest.main()
