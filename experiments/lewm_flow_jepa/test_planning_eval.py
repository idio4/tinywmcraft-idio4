import unittest
from types import SimpleNamespace

import jax
import numpy as np
import json
from pathlib import Path
import time
import torch

from goal_heads import GoalHead
from planning_eval import (CategoricalCEM, LatentModelAdapter, action_conditioning_diagnostics,
                           oracle_score, reduce_goal_probabilities, run_episode)
from mechanics_eval.scenarios import Engine, catalog
from train_model import build_model


class PlannerTests(unittest.TestCase):
    def test_goal_score_reductions_preserve_expected_step_behavior(self):
        probs = torch.tensor([[[.9, .1, .1], [.7, .3, .1]],
                              [[.2, .4, .8], [.4, .6, .6]]])
        self.assertTrue(torch.allclose(reduce_goal_probabilities(probs, "first"), torch.tensor([.8, .3])))
        self.assertTrue(torch.allclose(reduce_goal_probabilities(probs, "final"), torch.tensor([.1, .7])))
        self.assertTrue(torch.allclose(reduce_goal_probabilities(probs, "max"), torch.tensor([.8, .7])))
        self.assertTrue(torch.allclose(reduce_goal_probabilities(probs, "mean"), probs.mean((1, 2))))
        with self.assertRaises(ValueError):
            reduce_goal_probabilities(probs, "unknown")

    def test_cem_returns_finite_sequence_with_shared_shape(self):
        planner = CategoricalCEM(horizon=3, action_count=2, candidates=16,
                                 iterations=3, seed=7)
        seq, score = planner.optimize(lambda x: x.sum(axis=1).astype(float))
        self.assertEqual(seq.shape, (3,))
        self.assertTrue(np.all((seq >= 0) & (seq < 2)))
        self.assertEqual(score, 3.)

    def test_wallclock_cem_reports_complete_batches_and_overshoot(self):
        planner = CategoricalCEM(horizon=2, action_count=2, candidates=4,
                                 iterations=1, seed=7)

        def slow_score(candidates):
            time.sleep(.012)
            return candidates.sum(axis=1).astype(float)

        _, _, stats = planner.optimize_with_stats(slow_score, wallclock_budget_seconds=.025)
        self.assertGreaterEqual(stats["cem_rounds"], 2)
        self.assertEqual(stats["candidate_evaluations"], 4 * stats["cem_rounds"])
        self.assertGreaterEqual(stats["planning_seconds"], .025)
        self.assertAlmostEqual(stats["budget_overshoot_seconds"], stats["planning_seconds"] - .025)

    def test_oracle_uses_real_craftax_inventory_for_wood(self):
        engine = Engine()
        spec = next(x for x in catalog() if x.name == "gather_wood")
        state = engine.construct(spec, 82000000, context=2)
        candidates = np.array([[0] * 8, [5] + [0] * 7], dtype=np.int64)
        scores = oracle_score(engine, state, candidates, jax.random.PRNGKey(12), "wood")
        self.assertEqual(scores.tolist(), [0., 1.])

    def test_oracle_episode_records_actual_craftax_collection_achievement(self):
        engine = Engine()
        args = SimpleNamespace(context=2, horizon=8, candidates=16, iterations=2,
                               elite_fraction=.125, alpha=.25, episode_limit=8)
        for goal, scenario in (("wood", "gather_wood"), ("stone", "gather_stone")):
            row = run_episode(engine, next(x for x in catalog() if x.name == scenario),
                              82_000_000, goal, "oracle", args, model_seed=7)
            self.assertTrue(row["success"])
            self.assertTrue(row["achievement"])
            self.assertGreaterEqual(row["final_inventory"], 1)

    def test_both_model_adapters_return_shared_candidate_shape(self):
        cfg = json.loads((Path(__file__).parent / "shared_config.json").read_text())
        history = np.zeros((cfg["history_size"], cfg["image_size"], cfg["image_size"], 3), np.uint8)
        candidates = np.zeros((3, cfg["planning_horizon"]), np.int64)
        for name in ("lewm", "flow_jepa"):
            model = build_model(name, cfg)
            head = GoalHead.build(cfg["latent_dim"])
            adapter = LatentModelAdapter(name, model, head, cfg, torch.device("cpu"))
            paths = adapter.predict(history, [0, 0], candidates, num_samples=4, sample_seed=19)
            self.assertEqual(tuple(paths.shape), (3, 4, cfg["planning_horizon"], cfg["latent_dim"]))
            for reduction in ("mean", "first", "final", "max", "discounted"):
                scores = adapter.score(history, [0, 0], candidates, goal_index=0,
                                       num_samples=4, sample_seed=19,
                                       score_reduction=reduction)
                self.assertEqual(scores.shape, (3,))

    def test_action_diagnostics_measure_do_transition_from_matched_states(self):
        class StubAdapter:
            def score(self, histories, incoming_actions, candidates, goal_index, num_samples, sample_seed,
                      **kwargs):
                return candidates[:, 0].astype(float) / 16

            def score_observation(self, rgb, goal_index):
                return .9

        engine = Engine()
        specs = {x.name: x for x in catalog()}
        args = SimpleNamespace(context=2, horizon=8, samples=4, model_seed=1)
        adapters = {name: StubAdapter() for name in ("lewm", "flow_jepa")}
        rows = action_conditioning_diagnostics(engine, specs, [82_000_000], adapters, args)
        for goal in ("wood", "stone"):
            do = next(r for r in rows if r["goal"] == goal and r["model"] == "lewm" and r["action"] == 5)
            noop = next(r for r in rows if r["goal"] == goal and r["model"] == "lewm" and r["action"] == 0)
            self.assertTrue(do["actual_achievement"])
            self.assertEqual(do["actual_inventory_delta"], 1)
            self.assertFalse(noop["actual_achievement"])
            self.assertGreater(do["predicted_goal_probability"], noop["predicted_goal_probability"])


if __name__ == "__main__":
    unittest.main()
