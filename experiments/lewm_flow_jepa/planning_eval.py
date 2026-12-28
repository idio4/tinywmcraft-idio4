"""Shared categorical CEM-MPC and paired Craftax wood/stone evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# The simulator runs on CPU while the frozen Torch model may use CUDA.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from goal_heads import GoalHead, local_copy
from train_model import build_model
from craftax.craftax_classic.constants import Action
from mechanics_eval.scenarios import Engine, catalog, facts, u8


class CategoricalCEM:
    def __init__(self, horizon=8, action_count=17, candidates=64, iterations=3,
                 elite_fraction=.125, alpha=.25, seed=0):
        if horizon < 1 or action_count < 2 or candidates < 2 or iterations < 1:
            raise ValueError("invalid CEM dimensions")
        if not 0 < elite_fraction <= 1 or not 0 <= alpha < 1:
            raise ValueError("elite_fraction must be in (0,1] and alpha in [0,1)")
        self.horizon = horizon
        self.action_count = action_count
        self.candidates = candidates
        self.iterations = iterations
        self.elite_count = max(1, int(round(candidates * elite_fraction)))
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)

    def optimize_with_stats(self, score_fn, wallclock_budget_seconds=None, synchronize=None):
        probs = np.full((self.horizon, self.action_count), 1 / self.action_count, dtype=np.float64)
        best_sequence, best_score = None, -np.inf
        if synchronize is not None:
            synchronize()
        started = time.perf_counter()
        rounds = 0
        candidate_evals = 0
        required_rounds = 1 if wallclock_budget_seconds is not None else self.iterations
        while rounds < required_rounds or (
            wallclock_budget_seconds is not None
            and time.perf_counter() - started < wallclock_budget_seconds
        ):
            candidates = np.stack([
                np.asarray([self.rng.choice(self.action_count, p=row) for row in probs], dtype=np.int64)
                for _ in range(self.candidates)
            ])
            scores = np.asarray(score_fn(candidates), dtype=np.float64)
            if synchronize is not None:
                synchronize()
            if scores.shape != (self.candidates,) or not np.all(np.isfinite(scores)):
                raise ValueError("CEM score function must return one finite score per sequence")
            elite_idx = np.argpartition(scores, -self.elite_count)[-self.elite_count:]
            if scores[elite_idx].max() > best_score:
                best_i = int(elite_idx[np.argmax(scores[elite_idx])])
                best_sequence, best_score = candidates[best_i].copy(), float(scores[best_i])
            counts = np.stack([
                np.bincount(candidates[elite_idx, t], minlength=self.action_count)
                for t in range(self.horizon)
            ]).astype(np.float64)
            elite_probs = counts / counts.sum(axis=1, keepdims=True)
            probs = self.alpha * probs + (1 - self.alpha) * elite_probs
            rounds += 1
            candidate_evals += len(candidates)
            if wallclock_budget_seconds is None and rounds >= self.iterations:
                break
            # One complete score batch is the minimum unit: it keeps candidate
            # arrays matched across models and exposes any budget overshoot.
            if wallclock_budget_seconds is not None and time.perf_counter() - started >= wallclock_budget_seconds:
                break
        elapsed = time.perf_counter() - started
        return best_sequence, best_score, {
            "candidate_evaluations": candidate_evals,
            "cem_rounds": rounds,
            "planning_seconds": elapsed,
            "budget_seconds": wallclock_budget_seconds,
            "budget_overshoot_seconds": (
                max(0.0, elapsed - wallclock_budget_seconds)
                if wallclock_budget_seconds is not None else None
            ),
        }

    def optimize(self, score_fn):
        sequence, score, _ = self.optimize_with_stats(score_fn)
        return sequence, score


class LatentModelAdapter:
    """Frozen model with a common history/action-sequence -> latent rollout API."""
    def __init__(self, model_name, model, goal_head, cfg, device):
        self.model_name, self.model, self.goal_head = model_name, model, goal_head
        self.cfg, self.device = cfg, device
        self.model.eval(); self.goal_head.eval()

    def predict(self, history_rgb, incoming_history_actions, action_sequences, num_samples=4,
                sample_seed=0):
        import torch
        import torch.nn.functional as F

        h, horizon, n = self.cfg["history_size"], self.cfg["planning_horizon"], len(action_sequences)
        history_rgb = np.asarray(history_rgb)
        action_sequences = np.asarray(action_sequences, dtype=np.int64)
        if history_rgb.shape[0] != h or action_sequences.shape != (n, horizon):
            raise ValueError("history/action sequence shape does not match model configuration")
        with torch.no_grad():
            pixels = torch.as_tensor(history_rgb, device=self.device).permute(0, 3, 1, 2).unsqueeze(0)
            encoded = self.model.encode({"pixels": pixels})["emb"]
            if encoded.ndim == 4:
                encoded = encoded.squeeze(2)
            repeats = n * num_samples
            latent_history = encoded.expand(repeats, -1, -1).clone()
            if self.model_name == "flow_jepa":
                seq = torch.as_tensor(action_sequences, device=self.device).repeat_interleave(num_samples, dim=0)
                onehot = F.one_hot(seq, self.cfg["action_count"]).float()
                acts = self.model.action_encoder(onehot)
                hist = latent_history.unsqueeze(2)
                generator = torch.Generator(device=self.device)
                generator.manual_seed(int(sample_seed))
                base_noise = torch.randn(
                    num_samples, horizon, 1, self.cfg["latent_dim"],
                    device=self.device, generator=generator,
                )
                noise = base_noise.unsqueeze(0).expand(n, -1, -1, -1, -1).reshape(
                    n * num_samples, horizon, 1, self.cfg["latent_dim"]
                )
                pred = self.model.predict(hist, acts, horizon=horizon, noise=noise).squeeze(2)
            else:
                # The first context-to-context incoming action followed by the
                # future sequence supplies H + horizon - 1 aligned actions.
                prev = int(incoming_history_actions[-1])
                all_actions = np.concatenate((np.full((n, 1), prev, np.int64), action_sequences), axis=1)
                all_actions = torch.as_tensor(all_actions, device=self.device).repeat_interleave(num_samples, dim=0)
                all_emb = self.model.action_encoder(F.one_hot(all_actions, self.cfg["action_count"]).float())
                states = []
                for step in range(horizon):
                    window = all_emb[:, step:step + h]
                    next_latent = self.model.predict(latent_history[:, -h:], window)[:, -1]
                    latent_history = torch.cat((latent_history, next_latent[:, None]), dim=1)
                    states.append(next_latent)
                pred = torch.stack(states, dim=1)
            return pred.reshape(n, num_samples, horizon, -1)

    def score(self, histories, incoming_actions, candidates, goal_index, num_samples=4,
              sample_seed=0, score_reduction="mean"):
        import torch
        if self.model_name == "lewm":
            num_samples = 1
        trajectories = self.predict(histories, incoming_actions, candidates, num_samples, sample_seed)
        with torch.no_grad():
            latent = trajectories.reshape(-1, trajectories.shape[-1])
            logits = self.goal_head(latent)[:, goal_index]
            probs = torch.sigmoid(logits).reshape(len(candidates), num_samples, self.cfg["planning_horizon"])
        # Keep the original mean as the default. It averages away an early
        # successful transition when later imagined states drift. The other
        # reductions are diagnostic/planning ablations over the same rollout.
        if score_reduction == "mean":
            scores = probs.mean(dim=(1, 2))
        elif score_reduction == "first":
            scores = probs[:, :, 0].mean(dim=1)
        elif score_reduction == "final":
            scores = probs[:, :, -1].mean(dim=1)
        elif score_reduction == "max":
            scores = probs.amax(dim=2).mean(dim=1)
        elif score_reduction == "discounted":
            discount = torch.arange(probs.shape[2], device=probs.device, dtype=probs.dtype)
            weights = torch.pow(0.8, discount)
            weights = weights / weights.sum()
            scores = (probs.mean(dim=1) * weights).sum(dim=1)
        else:
            raise ValueError(f"unknown score reduction {score_reduction!r}")
        return scores.cpu().numpy()

    def score_observation(self, rgb, goal_index):
        """Classify one actual rendered observation with the frozen goal head."""
        import torch

        pixels = torch.as_tensor(np.asarray(rgb).copy(), device=self.device).permute(2, 0, 1)[None, None]
        with torch.no_grad():
            latent = self.model.encode({"pixels": pixels})["emb"]
            if latent.ndim == 4:
                latent = latent.squeeze(2)
            probability = torch.sigmoid(self.goal_head(latent.reshape(-1, latent.shape[-1]))[:, goal_index])
        return float(probability[0].cpu())


def load_adapter(model_name, checkpoint, head_checkpoint, config_path, device):
    import torch
    cfg = json.loads(Path(config_path).read_text())
    world = torch.load(local_copy(checkpoint), map_location="cpu", weights_only=False)
    probe = torch.load(local_copy(head_checkpoint), map_location="cpu", weights_only=False)
    if world["metadata"]["model"] != model_name or probe["model"] != model_name:
        raise ValueError("model name does not match checkpoint/head")
    trained_cfg = world["metadata"]["config"]
    model = build_model(model_name, trained_cfg)
    model.load_state_dict(world["model"])
    head = GoalHead.build(trained_cfg["latent_dim"])
    head.load_state_dict(probe["head"])
    model.to(device); head.to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in head.parameters():
        parameter.requires_grad_(False)
    return LatentModelAdapter(model_name, model, head, trained_cfg, device)


def inventory_goal_index(goal):
    if goal == "wood":
        return 0
    if goal == "stone":
        return 1
    raise ValueError(goal)


def achievement_goal_index(goal):
    # Craftax Classic Achievement enum: COLLECT_WOOD=0, COLLECT_STONE=9.
    if goal == "wood":
        return 0
    if goal == "stone":
        return 9
    raise ValueError(goal)


def oracle_score(engine, state, candidates, key, goal):
    """Score the mean future inventory-presence indicator."""
    import jax

    goal_field = goal
    scores = []
    for i, sequence in enumerate(candidates):
        rollout_state = state
        done = False
        progress = []
        for t, action in enumerate(sequence):
            # Common random numbers across candidates make stochastic outcome
            # comparisons paired at each simulated time step.
            step_key = jax.random.fold_in(key, t)
            _, rollout_state, _, done, _ = engine.step(step_key, rollout_state, int(action))
            progress.append(float(getattr(rollout_state.inventory, goal_field) > 0))
            if bool(done):
                progress.extend([progress[-1]] * (len(sequence) - len(progress)))
                break
        scores.append(float(np.mean(progress)))
    return np.asarray(scores, dtype=np.float64)


def make_planner(args, seed):
    return CategoricalCEM(args.horizon, 17, args.candidates, args.iterations,
                          args.elite_fraction, args.alpha, seed)


def run_episode(engine, spec, seed, goal, planner_type, args, adapter=None, model_seed=0,
                planning_mode="equal_candidates"):
    import jax

    state = engine.construct(spec, seed, context=args.context)
    initial_position = state.player_position
    execution_root = jax.random.PRNGKey(seed + 500_000)
    planning_root = jax.random.PRNGKey(seed + 900_000)
    frames, incoming_actions = [], []
    previous_action = 0
    planner = make_planner(args, model_seed)
    achieved_step = 0 if bool(np.asarray(state.achievements)[achievement_goal_index(goal)]) else None
    action_stats = []
    goal_index = inventory_goal_index(goal)
    for step in range(args.episode_limit):
        frames.append(u8(engine.render(state)))
        incoming_actions.append(previous_action)
        history = np.asarray(frames[-args.context:])
        hist_actions = incoming_actions[-args.context:]
        if len(history) < args.context:
            history = np.concatenate([np.repeat(history[:1], args.context - len(history), axis=0), history])
            hist_actions = [0] * (args.context - len(hist_actions)) + hist_actions
        if planner_type == "oracle":
            planning_key = jax.random.fold_in(planning_root, step)
            score_fn = lambda candidates: oracle_score(engine, state, candidates, planning_key, goal)
        else:
            score_fn = lambda candidates: adapter.score(history, hist_actions, candidates,
                                                        goal_index, args.samples,
                                                        sample_seed=model_seed + step,
                                                        score_reduction=getattr(args, "score_reduction", "mean"))
        budget = args.wallclock_budget_seconds if planning_mode == "wallclock" else None
        synchronize = None
        if adapter is not None and adapter.device.type == "cuda":
            synchronize = lambda: __import__("torch").cuda.synchronize(adapter.device)
        sequence, planned_score, plan_stats = planner.optimize_with_stats(score_fn, budget, synchronize)
        action_stats.append({
            "decision_step": step,
            "planning_seconds": plan_stats["planning_seconds"],
            "candidate_evaluations": plan_stats["candidate_evaluations"],
            "cem_rounds": plan_stats["cem_rounds"],
            "budget_overshoot_seconds": plan_stats["budget_overshoot_seconds"],
            "planned_score": planned_score,
            "chosen_action": int(sequence[0]),
        })
        action = int(sequence[0])
        key = jax.random.fold_in(execution_root, step)
        _, state, reward, done, _ = engine.step(key, state, action)
        previous_action = action
        achievement_index = achievement_goal_index(goal)
        achievement = bool(np.asarray(state.achievements)[achievement_index])
        current = achievement
        if current and achieved_step is None:
            achieved_step = step + 1
            break
        if bool(done):
            break
    return {
        "goal": goal, "seed": seed, "planner": planner_type, "planning_mode": planning_mode,
        "success": bool(np.asarray(state.achievements)[achievement_goal_index(goal)]),
        "steps_to_success": achieved_step, "steps_executed": len(action_stats),
        "planning_seconds_per_action": float(np.mean([x["planning_seconds"] for x in action_stats])),
        "planning_seconds_total": float(np.sum([x["planning_seconds"] for x in action_stats])),
        "planning_seconds_per_action_json": json.dumps([x["planning_seconds"] for x in action_stats]),
        "candidate_evaluations_total": int(np.sum([x["candidate_evaluations"] for x in action_stats])),
        "candidate_evaluations_per_action": float(np.mean([x["candidate_evaluations"] for x in action_stats])),
        "candidate_evaluations_per_action_json": json.dumps([x["candidate_evaluations"] for x in action_stats]),
        "cem_rounds_per_action": float(np.mean([x["cem_rounds"] for x in action_stats])),
        "cem_rounds_per_action_json": json.dumps([x["cem_rounds"] for x in action_stats]),
        "planning_action_stats_json": json.dumps(action_stats),
        "wallclock_budget_seconds": args.wallclock_budget_seconds if planning_mode == "wallclock" else None,
        "mean_budget_overshoot_seconds": (
            float(np.mean([x["budget_overshoot_seconds"] for x in action_stats]))
            if planning_mode == "wallclock" else None
        ),
        "final_inventory": int(getattr(state.inventory, goal)),
        "achievement": bool(np.asarray(state.achievements)[achievement_goal_index(goal)]),
        "final_health": int(state.player_health),
    }


def warm_up_adapter(engine, spec, adapter, args, seed):
    """Exercise the full encoder, predictor and goal head before timed episodes."""
    import torch

    state = engine.construct(spec, seed, context=args.context)
    frame0 = u8(engine.render(state))
    import jax
    _, state, _, _, _ = engine.step(jax.random.PRNGKey(seed + 710_000), state, Action.NOOP.value)
    frame1 = u8(engine.render(state))
    history = np.stack((frame0, frame1))
    candidates = np.zeros((args.candidates, args.horizon), dtype=np.int64)
    if adapter.device.type == "cuda":
        torch.cuda.synchronize(adapter.device)
    started = time.perf_counter()
    adapter.score(history, [0] * args.context, candidates, 0, args.samples, sample_seed=seed)
    if adapter.device.type == "cuda":
        torch.cuda.synchronize(adapter.device)
    return time.perf_counter() - started


def action_conditioning_diagnostics(engine, specs, seeds, adapters, args):
    """Compare all first actions from matched Craftax states and verify true effects."""
    import jax

    rows = []
    action_count = 17
    actions = np.arange(action_count, dtype=np.int64)
    sequences = np.zeros((action_count, args.horizon), dtype=np.int64)
    sequences[:, 0] = actions
    for goal, scenario in (("wood", "gather_wood"), ("stone", "gather_stone")):
        spec = specs[scenario]
        goal_index = inventory_goal_index(goal)
        achievement_index = achievement_goal_index(goal)
        for seed in seeds:
            state0 = engine.construct(spec, seed, context=args.context)
            frame0 = u8(engine.render(state0))
            context_key = jax.random.fold_in(jax.random.PRNGKey(seed + 700_000), 0)
            _, base_state, _, _, _ = engine.step(context_key, state0, Action.NOOP.value)
            frame1 = u8(engine.render(base_state))
            history = np.stack((frame0, frame1))
            incoming_actions = [Action.NOOP.value, Action.NOOP.value]
            inventory_before = int(getattr(base_state.inventory, goal))
            transition_key = jax.random.fold_in(jax.random.PRNGKey(seed + 800_000), 0)
            transitions = []
            for action in actions:
                _, next_state, _, _, _ = engine.step(transition_key, base_state, int(action))
                inventory_after = int(getattr(next_state.inventory, goal))
                transitions.append({
                    "inventory_before": inventory_before,
                    "inventory_after": inventory_after,
                    "inventory_delta": inventory_after - inventory_before,
                    "achievement": bool(np.asarray(next_state.achievements)[achievement_index]),
                    "actual_label": int(inventory_after > 0),
                    "frame": u8(engine.render(next_state)),
                })
            for model_name, adapter in adapters.items():
                scores = adapter.score(history, incoming_actions, sequences, goal_index, args.samples,
                                       sample_seed=args.model_seed + seed,
                                       score_reduction=getattr(args, "score_reduction", "mean"))
                ranks = np.asarray([1 + int(np.sum(scores > value)) for value in scores], dtype=np.int64)
                for action, score, rank, transition in zip(actions, scores, ranks, transitions):
                    actual_head_score = adapter.score_observation(transition["frame"], goal_index)
                    label = transition["actual_label"]
                    rows.append({
                        "goal": goal,
                        "seed": seed,
                        "model": model_name,
                        "action": int(action),
                        "action_name": Action(int(action)).name,
                        "predicted_goal_probability": float(score),
                        "rank": int(rank),
                        "is_do": int(action) == Action.DO.value,
                        "is_noop": int(action) == Action.NOOP.value,
                        "actual_inventory_before": transition["inventory_before"],
                        "actual_inventory_after": transition["inventory_after"],
                        "actual_inventory_delta": transition["inventory_delta"],
                        "actual_achievement": transition["achievement"],
                        "actual_label": label,
                        "actual_post_transition_head_probability": actual_head_score,
                        "actual_post_transition_head_correct": int((actual_head_score >= .5) == bool(label)),
                    })
    return rows


def summarize_action_diagnostics(rows):
    summary = {}
    for goal in ("wood", "stone"):
        summary[goal] = {}
        for model in ("lewm", "flow_jepa"):
            selected = [r for r in rows if r["goal"] == goal and r["model"] == model]
            by_action = {}
            for action in range(17):
                group = [r for r in selected if r["action"] == action]
                scores = np.asarray([r["predicted_goal_probability"] for r in group], dtype=float)
                by_action[str(action)] = {
                    "name": group[0]["action_name"],
                    "score_mean": float(np.mean(scores)),
                    "score_std": float(np.std(scores)),
                    "score_values": scores.tolist(),
                    "rank_mean": float(np.mean([r["rank"] for r in group])),
                    "rank_values": [r["rank"] for r in group],
                    "actual_label_values": [r["actual_label"] for r in group],
                    "mean_inventory_delta": float(np.mean([r["actual_inventory_delta"] for r in group])),
                    "achievement_rate": float(np.mean([r["actual_achievement"] for r in group])),
                }
            do_rows = [r for r in selected if r["is_do"]]
            noop_rows = [r for r in selected if r["is_noop"]]
            probs = np.asarray([r["actual_post_transition_head_probability"] for r in selected], dtype=float)
            labels = np.asarray([r["actual_label"] for r in selected], dtype=bool)
            summary[goal][model] = {
                "episodes": len({r["seed"] for r in selected}),
                "action_score_distribution": by_action,
                "do_vs_noop_probability_margin_mean": float(np.mean([
                    do["predicted_goal_probability"] - noop["predicted_goal_probability"]
                    for do, noop in zip(do_rows, noop_rows)
                ])),
                "do_vs_noop_probability_margin_values": [
                    do["predicted_goal_probability"] - noop["predicted_goal_probability"]
                    for do, noop in zip(do_rows, noop_rows)
                ],
                "do_rank_mean": float(np.mean([r["rank"] for r in do_rows])),
                "do_top1_rate": float(np.mean([r["rank"] == 1 for r in do_rows])),
                "actual_state_head_accuracy": float(np.mean([r["actual_post_transition_head_correct"] for r in selected])),
                "actual_state_head_brier": float(np.mean((probs - labels.astype(float)) ** 2)),
                "actual_state_head_mean_probability_by_label": {
                    str(label): (float(probs[labels == bool(label)].mean()) if np.any(labels == bool(label)) else None)
                    for label in (0, 1)
                },
            }
    return summary


def evaluate(args, task=None):
    import torch

    if args.episodes < 1:
        raise ValueError("episodes must be positive")
    if args.planning_mode == "wallclock" and args.wallclock_budget_seconds <= 0:
        raise ValueError("wallclock budget must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA was required for the Torch planner, but it is unavailable")
    engine = Engine()
    specs = {x.name: x for x in catalog()}
    configured = json.loads(Path(args.config).read_text())
    if args.context != configured["history_size"] or args.horizon != configured["planning_horizon"]:
        raise ValueError("planner context/horizon must match both trained model configs")
    # These are fresh held-out evaluation keys. The controlled label data uses
    # seeds 61023 + episode*7919; original TinyWMCraft pretraining reset keys
    # were not published, so their seed disjointness cannot be proven.
    label_seeds = set((61023 + i * 7919) for i in range(100))
    seeds = [args.eval_seed + i for i in range(args.episodes)]
    if label_seeds.intersection(seeds):
        raise ValueError("evaluation seeds overlap goal-label episodes")
    oracle_preflight_rows = []
    for goal, scenario in (("wood", "gather_wood"), ("stone", "gather_stone")):
        for seed in seeds:
            oracle_preflight_rows.append(run_episode(engine, specs[scenario], seed, goal, "oracle", args,
                                                     model_seed=args.model_seed + seed,
                                                     planning_mode="equal_candidates"))
            print(json.dumps({"phase": "oracle_preflight", "goal": goal, "seed": seed,
                              "success": oracle_preflight_rows[-1]["success"]}), flush=True)
    preflight_rates = {
        goal: float(np.mean([r["success"] for r in oracle_preflight_rows if r["goal"] == goal]))
        for goal in ("wood", "stone")
    }
    if any(rate < args.oracle_min_success_rate for rate in preflight_rates.values()):
        args.out.mkdir(parents=True, exist_ok=True)
        preflight_path = args.out / "oracle_preflight.csv"
        with preflight_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(oracle_preflight_rows[0])); writer.writeheader(); writer.writerows(oracle_preflight_rows)
        if task:
            task.upload_artifact("oracle_preflight", artifact_object=str(preflight_path), wait_on_upload=True)
        raise RuntimeError(
            f"oracle success rates {preflight_rates} are below required {args.oracle_min_success_rate:.3f}; "
            "check task feasibility or planner settings before model comparison"
        )
    # Validate that the oracle can solve both tasks before loading/evaluating the
    # learned models, as required for interpreting model-planning failures.
    adapters = {name: load_adapter(name, args.checkpoints[name], args.heads[name], args.config, device)
                for name in ("lewm", "flow_jepa")}
    if any(args.context != adapter.cfg["history_size"] or args.horizon != adapter.cfg["planning_horizon"]
           for adapter in adapters.values()):
        raise ValueError("planner context/horizon differ from a checkpoint config")

    warmup_seconds = {
        name: warm_up_adapter(engine, specs["gather_wood"], adapter, args, args.eval_seed)
        for name, adapter in adapters.items()
    }
    diagnostic_rows = action_conditioning_diagnostics(engine, specs, seeds, adapters, args)
    diagnostic_summary = summarize_action_diagnostics(diagnostic_rows)
    args.out.mkdir(parents=True, exist_ok=True)
    diagnostic_path = args.out / "action_conditioning_diagnostics.csv"
    diagnostic_summary_path = args.out / "action_conditioning_diagnostics.json"
    with diagnostic_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(diagnostic_rows[0]))
        writer.writeheader(); writer.writerows(diagnostic_rows)
    diagnostic_summary_path.write_text(json.dumps({
        "evaluation_seed_range": [seeds[0], seeds[-1]],
        "controlled_state_protocol": "one NOOP context transition, then each action from the same state and common JAX key",
        "diagnostics": diagnostic_summary,
    }, indent=2) + "\n")

    # In wall-clock mode the fixed-candidate oracle run above is only a feasibility
    # gate. All three planners are then evaluated at the requested time budget.
    oracle_rows = oracle_preflight_rows if args.planning_mode == "equal_candidates" else []
    if args.planning_mode == "wallclock":
        for goal, scenario in (("wood", "gather_wood"), ("stone", "gather_stone")):
            for seed in seeds:
                row = run_episode(engine, specs[scenario], seed, goal, "oracle", args,
                                  model_seed=args.model_seed + seed, planning_mode="wallclock")
                oracle_rows.append(row)
                print(json.dumps({"phase": "oracle_wallclock", "goal": goal, "seed": seed,
                                  "success": row["success"], "planning_seconds_per_action": row["planning_seconds_per_action"],
                                  "candidate_evaluations_per_action": row["candidate_evaluations_per_action"]}), flush=True)
    rows = []
    for goal, scenario in (("wood", "gather_wood"), ("stone", "gather_stone")):
        for seed in seeds:
            for name in ("lewm", "flow_jepa"):
                row = run_episode(engine, specs[scenario], seed, goal, name, args,
                                  adapters[name], args.model_seed + seed,
                                  planning_mode=args.planning_mode)
                rows.append(row)
                print(json.dumps({"phase": name, "goal": goal, "seed": seed, "success": row["success"],
                                  "planning_mode": args.planning_mode,
                                  "planning_seconds_per_action": row["planning_seconds_per_action"],
                                  "candidate_evaluations_per_action": row["candidate_evaluations_per_action"],
                                  "mean_budget_overshoot_seconds": row["mean_budget_overshoot_seconds"]}), flush=True)
    rows.extend(oracle_rows)
    suffix = "" if args.planning_mode == "equal_candidates" else "_wallclock"
    results_path = args.out / f"paired_goal_evaluation{suffix}.csv"
    summary_path = args.out / f"summary{suffix}.json"
    preflight_path = args.out / "oracle_preflight.csv"
    with results_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {}
    for goal in ("wood", "stone"):
        summary[goal] = {}
        for planner in ("lewm", "flow_jepa", "oracle"):
            selected = [r for r in rows if r["goal"] == goal and r["planner"] == planner]
            decision_times = [x for r in selected for x in json.loads(r["planning_seconds_per_action_json"])]
            decision_counts = [x for r in selected for x in json.loads(r["candidate_evaluations_per_action_json"])]
            decision_overshoots = [x["budget_overshoot_seconds"] for r in selected
                                   for x in json.loads(r["planning_action_stats_json"])
                                   if x["budget_overshoot_seconds"] is not None]
            summary[goal][planner] = {
                "successes": sum(r["success"] for r in selected),
                "episodes": len(selected),
                "success_rate": float(np.mean([r["success"] for r in selected])),
                "mean_steps_to_success": float(np.mean([r["steps_to_success"] for r in selected if r["steps_to_success"] is not None])) if any(r["steps_to_success"] is not None for r in selected) else None,
                "mean_planning_seconds_per_action": float(np.mean([r["planning_seconds_per_action"] for r in selected])),
                "planning_seconds_per_action_p50": float(np.percentile(decision_times, 50)),
                "planning_seconds_per_action_p90": float(np.percentile(decision_times, 90)),
                "candidate_evaluations_per_action_mean": float(np.mean(decision_counts)),
                "candidate_evaluations_per_action_p50": float(np.percentile(decision_counts, 50)),
                "candidate_evaluations_per_action_p90": float(np.percentile(decision_counts, 90)),
                "budget_overshoot_seconds_mean": float(np.mean(decision_overshoots)) if decision_overshoots else None,
                "budget_overshoot_seconds_p90": float(np.percentile(decision_overshoots, 90)) if decision_overshoots else None,
            }
    summary_path.write_text(json.dumps({
        "settings": vars(args),
        "planning_mode": args.planning_mode,
        "score_reduction": getattr(args, "score_reduction", "mean"),
        "wallclock_budget_is_soft": args.planning_mode == "wallclock",
        "wallclock_budget_seconds_per_decision": args.wallclock_budget_seconds if args.planning_mode == "wallclock" else None,
        "fixed_candidate_count_and_rounds": [args.candidates, args.iterations],
        "model_adapter_warmup_seconds": warmup_seconds,
        "oracle_preflight_success_rates": preflight_rates,
        "evaluation_seed_range": [seeds[0], seeds[-1]],
        "goal_label_seed_overlap": False,
        "original_training_seed_provenance": "unavailable in public TinyWMCraft archive; disjointness cannot be proven",
        "success_definition": "Craftax Classic COLLECT_WOOD/COLLECT_STONE achievement flag",
        "planner_score": "mean probability/inventory presence across future horizon",
        "action_conditioning_diagnostics": "action_conditioning_diagnostics.json",
        "summary": summary,
    }, indent=2, default=str) + "\n")
    if not preflight_path.exists():
        with preflight_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(oracle_preflight_rows[0]))
            writer.writeheader(); writer.writerows(oracle_preflight_rows)
    if task:
        for key, path in ((f"paired_results{suffix}", results_path),
                          (f"summary{suffix or '_fixed'}", summary_path),
                          ("oracle_preflight", preflight_path),
                          ("action_conditioning_rows", diagnostic_path),
                          ("action_conditioning_summary", diagnostic_summary_path)):
            if not task.upload_artifact(key, artifact_object=str(path), wait_on_upload=True):
                raise RuntimeError(f"ClearML failed to upload {key}")
        logger = task.get_logger()
        for goal, planners in summary.items():
            for planner, values in planners.items():
                series = f"{goal}/{planner}/{args.planning_mode}"
                logger.report_scalar(series, "success_rate", values["success_rate"], iteration=0)
                logger.report_scalar(series, "planning_seconds_per_action",
                                     values["mean_planning_seconds_per_action"], iteration=0)
                logger.report_scalar(series, "planning_seconds_per_action_p90",
                                     values["planning_seconds_per_action_p90"], iteration=0)
                logger.report_scalar(series, "candidate_evaluations_per_action_mean",
                                     values["candidate_evaluations_per_action_mean"], iteration=0)
                if values["budget_overshoot_seconds_mean"] is not None:
                    logger.report_scalar(series, "budget_overshoot_seconds_mean",
                                         values["budget_overshoot_seconds_mean"], iteration=0)
        for goal, models in diagnostic_summary.items():
            for model, values in models.items():
                series = f"diagnostics/{goal}/{model}"
                logger.report_scalar(series, "do_noop_probability_margin_mean",
                                     values["do_vs_noop_probability_margin_mean"], iteration=0)
                logger.report_scalar(series, "do_top1_rate", values["do_top1_rate"], iteration=0)
                logger.report_scalar(series, "actual_state_head_accuracy",
                                     values["actual_state_head_accuracy"], iteration=0)
        task.close()
    print(json.dumps({"summary": summary, "action_conditioning_diagnostics": diagnostic_summary}, indent=2))
    return rows, {"planning": summary, "action_conditioning_diagnostics": diagnostic_summary}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lewm-checkpoint", required=True)
    p.add_argument("--flow-jepa-checkpoint", required=True)
    p.add_argument("--lewm-head", required=True)
    p.add_argument("--flow-jepa-head", required=True)
    p.add_argument("--config", type=Path, default=HERE / "shared_config.json")
    p.add_argument("--out", type=Path, default=Path("runs/lewm_flow_jepa/planning_eval"))
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--eval-seed", type=int, default=82_000_000)
    p.add_argument("--model-seed", type=int, default=4300)
    p.add_argument("--episode-limit", type=int, default=32)
    p.add_argument("--context", type=int, default=2)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--candidates", type=int, default=64)
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--elite-fraction", type=float, default=.125)
    p.add_argument("--alpha", type=float, default=.25)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--score-reduction", choices=("mean", "first", "final", "max", "discounted"),
                   default="mean")
    p.add_argument("--planning-mode", choices=("equal_candidates", "wallclock"), default="equal_candidates")
    p.add_argument("--wallclock-budget-seconds", type=float, default=.10)
    p.add_argument("--oracle-min-success-rate", type=float, default=1.0)
    p.add_argument("--require-cuda", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--clearml", action="store_true")
    task = None
    if "--clearml" in sys.argv or os.environ.get("CLEARML_TASK_ID"):
        from clearml import Task
        task = Task.init(project_name="Craftax JEPA", task_name="craftax-paired-planning-evaluation",
                         reuse_last_task_id=bool(os.environ.get("CLEARML_TASK_ID")),
                         auto_connect_frameworks=False, auto_connect_arg_parser=True)
    a = p.parse_args()
    a.checkpoints = {"lewm": a.lewm_checkpoint, "flow_jepa": a.flow_jepa_checkpoint}
    a.heads = {"lewm": a.lewm_head, "flow_jepa": a.flow_jepa_head}
    a.require_cuda = a.require_cuda or (task is not None and not a.allow_cpu)
    evaluate(a, task)


if __name__ == "__main__":
    main()
