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

    def optimize(self, score_fn):
        probs = np.full((self.horizon, self.action_count), 1 / self.action_count, dtype=np.float64)
        best_sequence, best_score = None, -np.inf
        for _ in range(self.iterations):
            candidates = np.stack([
                np.asarray([self.rng.choice(self.action_count, p=row) for row in probs], dtype=np.int64)
                for _ in range(self.candidates)
            ])
            scores = np.asarray(score_fn(candidates), dtype=np.float64)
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
        return best_sequence, best_score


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
              sample_seed=0):
        import torch
        if self.model_name == "lewm":
            num_samples = 1
        trajectories = self.predict(histories, incoming_actions, candidates, num_samples, sample_seed)
        with torch.no_grad():
            latent = trajectories.reshape(-1, trajectories.shape[-1])
            logits = self.goal_head(latent)[:, goal_index]
            probs = torch.sigmoid(logits).reshape(len(candidates), num_samples, self.cfg["planning_horizon"])
        return probs.mean(dim=(1, 2)).cpu().numpy()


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


def run_episode(engine, spec, seed, goal, planner_type, args, adapter=None, model_seed=0):
    import jax

    state = engine.construct(spec, seed, context=args.context)
    initial_position = state.player_position
    execution_root = jax.random.PRNGKey(seed + 500_000)
    planning_root = jax.random.PRNGKey(seed + 900_000)
    frames, incoming_actions = [], []
    previous_action = 0
    planner = make_planner(args, model_seed)
    achieved_step = 0 if bool(np.asarray(state.achievements)[achievement_goal_index(goal)]) else None
    planning_times = []
    goal_index = inventory_goal_index(goal)
    for step in range(args.episode_limit):
        frames.append(u8(engine.render(state)))
        incoming_actions.append(previous_action)
        history = np.asarray(frames[-args.context:])
        hist_actions = incoming_actions[-args.context:]
        if len(history) < args.context:
            history = np.concatenate([np.repeat(history[:1], args.context - len(history), axis=0), history])
            hist_actions = [0] * (args.context - len(hist_actions)) + hist_actions
        start = time.perf_counter()
        if planner_type == "oracle":
            planning_key = jax.random.fold_in(planning_root, step)
            score_fn = lambda candidates: oracle_score(engine, state, candidates, planning_key, goal)
        else:
            score_fn = lambda candidates: adapter.score(history, hist_actions, candidates,
                                                        goal_index, args.samples,
                                                        sample_seed=model_seed + step)
        sequence, planned_score = planner.optimize(score_fn)
        planning_times.append(time.perf_counter() - start)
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
        "goal": goal, "seed": seed, "planner": planner_type,
        "success": bool(np.asarray(state.achievements)[achievement_goal_index(goal)]),
        "steps_to_success": achieved_step, "steps_executed": len(planning_times),
        "planning_seconds_per_action": float(np.mean(planning_times)),
        "planning_seconds_total": float(np.sum(planning_times)),
        "final_inventory": int(getattr(state.inventory, goal)),
        "achievement": bool(np.asarray(state.achievements)[achievement_goal_index(goal)]),
        "final_health": int(state.player_health),
    }


def evaluate(args, task=None):
    import torch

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
    rows = []
    oracle_rows = []
    for goal, scenario in (("wood", "gather_wood"), ("stone", "gather_stone")):
        for seed in seeds:
            oracle_rows.append(run_episode(engine, specs[scenario], seed, goal, "oracle", args,
                                           model_seed=args.model_seed + seed))
            print(json.dumps({"phase": "oracle", "goal": goal, "seed": seed, "success": oracle_rows[-1]["success"]}), flush=True)
    oracle_rate = float(np.mean([row["success"] for row in oracle_rows]))
    if oracle_rate < args.oracle_min_success_rate:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "oracle_preflight.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(oracle_rows[0])); writer.writeheader(); writer.writerows(oracle_rows)
        if task:
            task.upload_artifact("oracle_preflight", artifact_object=str(args.out / "oracle_preflight.csv"), wait_on_upload=True)
        raise RuntimeError(
            f"oracle success rate {oracle_rate:.3f} is below required {args.oracle_min_success_rate:.3f}; "
            "check task feasibility or planner settings before model comparison"
        )
    # Validate that the oracle can solve both tasks before loading/evaluating the
    # learned models, as required for interpreting model-planning failures.
    adapters = {name: load_adapter(name, args.checkpoints[name], args.heads[name], args.config, device)
                for name in ("lewm", "flow_jepa")}
    if any(args.context != adapter.cfg["history_size"] or args.horizon != adapter.cfg["planning_horizon"]
           for adapter in adapters.values()):
        raise ValueError("planner context/horizon differ from a checkpoint config")
    for goal, scenario in (("wood", "gather_wood"), ("stone", "gather_stone")):
        for seed in seeds:
            for name in ("lewm", "flow_jepa"):
                row = run_episode(engine, specs[scenario], seed, goal, name, args, adapters[name], args.model_seed + seed)
                rows.append(row)
                print(json.dumps({"phase": name, "goal": goal, "seed": seed, "success": row["success"]}), flush=True)
    rows.extend(oracle_rows)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "paired_goal_evaluation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {}
    for goal in ("wood", "stone"):
        summary[goal] = {}
        for planner in ("lewm", "flow_jepa", "oracle"):
            selected = [r for r in rows if r["goal"] == goal and r["planner"] == planner]
            summary[goal][planner] = {
                "successes": sum(r["success"] for r in selected),
                "episodes": len(selected),
                "success_rate": float(np.mean([r["success"] for r in selected])),
                "mean_steps_to_success": float(np.mean([r["steps_to_success"] for r in selected if r["steps_to_success"] is not None])) if any(r["steps_to_success"] is not None for r in selected) else None,
                "mean_planning_seconds_per_action": float(np.mean([r["planning_seconds_per_action"] for r in selected])),
            }
    (args.out / "summary.json").write_text(json.dumps({
        "settings": vars(args),
        "evaluation_seed_range": [seeds[0], seeds[-1]],
        "goal_label_seed_overlap": False,
        "original_training_seed_provenance": "unavailable in public TinyWMCraft archive; disjointness cannot be proven",
        "success_definition": "Craftax Classic COLLECT_WOOD/COLLECT_STONE achievement flag",
        "planner_score": "mean probability/inventory presence across future horizon",
        "summary": summary,
    }, indent=2, default=str) + "\n")
    if task:
        for key, path in (("paired_results", args.out / "paired_goal_evaluation.csv"),
                          ("summary", args.out / "summary.json")):
            if not task.upload_artifact(key, artifact_object=str(path), wait_on_upload=True):
                raise RuntimeError(f"ClearML failed to upload {key}")
        logger = task.get_logger()
        for goal, planners in summary.items():
            for planner, values in planners.items():
                logger.report_scalar(f"{goal}/{planner}", "success_rate", values["success_rate"], iteration=0)
                logger.report_scalar(f"{goal}/{planner}", "planning_seconds_per_action",
                                     values["mean_planning_seconds_per_action"], iteration=0)
        task.close()
    print(json.dumps(summary, indent=2))
    return rows, summary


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
