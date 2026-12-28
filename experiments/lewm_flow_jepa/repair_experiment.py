"""Train leakage-checked goal readouts and compare first-step scoring with baseline."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from collect_labeled import collect
from goal_heads import episode_split, run as train_goal_head
from planning_eval import evaluate, load_adapter
from train_model import build_model
from mechanics_eval.scenarios import Engine, catalog, u8


def paired_latent_diagnostics(checkpoints, heads, config, out, require_cuda=False, count=20):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from craftax.craftax_classic.constants import BlockType as B
    from planning_eval import inventory_goal_index

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA required for paired latent diagnostics")
    cfg = json.loads(Path(config).read_text())
    engine, specs = Engine(), {s.name: s for s in catalog()}
    adapters = {}
    for model_name, checkpoint in checkpoints.items():
        adapters[model_name] = load_adapter(model_name, checkpoint, heads[model_name], config, device)

    rows, horizon_rows = [], []
    controls = (("wood", "gather_wood", "successful"),
                ("wood", "gather_empty", "failed"),
                ("stone", "gather_stone", "successful"),
                ("stone", "gather_stone_no_tool", "failed"))
    for goal, scenario, control in controls:
        for idx in range(count):
            seed = 91_000_000 + idx
            state = engine.construct(specs[scenario], seed, context=2)
            rng = np.random.default_rng(seed)
            grid = state.map
            terrain = np.asarray([B.GRASS.value, B.TREE.value, B.STONE.value,
                                  B.WATER.value, B.PATH.value, B.SAND.value])
            for row in range(27, 38):
                for col in range(27, 38):
                    if 30 <= row <= 34 and 30 <= col <= 34:
                        continue
                    grid = grid.at[row, col].set(int(rng.choice(terrain)))
            state = state.replace(map=grid)
            frame0 = u8(engine.render(state))
            key0 = jax.random.fold_in(jax.random.PRNGKey(seed), 0)
            _, base, _, _, _ = engine.step(key0, state, 0)
            frame1 = u8(engine.render(base))
            transition_key = jax.random.fold_in(jax.random.PRNGKey(seed), 1)
            actual = []
            for action in (5, 0):
                _, nxt, _, _, _ = engine.step(transition_key, base, action)
                actual.append(u8(engine.render(nxt)))
            base_count = int(getattr(base.inventory, goal))
            do_count = int(getattr(engine.step(transition_key, base, 5)[1].inventory, goal))
            seq = np.zeros((2, cfg["planning_horizon"]), np.int64)
            seq[:, 0] = [5, 0]
            history = np.stack((frame0, frame1))
            goal_idx = inventory_goal_index(goal)
            for model_name, adapter in adapters.items():
                pred = adapter.predict(history, [0, 0], seq, num_samples=4, sample_seed=seed)
                pred1 = pred[:, :, 0].mean(dim=1)
                with torch.no_grad():
                    pixels = torch.as_tensor(np.asarray(actual).copy(), device=device).permute(0, 3, 1, 2)[:, None]
                    z = adapter.model.encode({"pixels": pixels})["emb"]
                    if z.ndim == 4: z = z.squeeze(2)
                    z = z.reshape(2, -1)
                p_do, p_noop = pred1[0], pred1[1]
                z_do, z_noop = z[0], z[1]
                d_do, d_noop = torch.linalg.vector_norm(p_do-z_do), torch.linalg.vector_norm(p_do-z_noop)
                real_delta, predicted_delta = z_do-z_noop, p_do-p_noop
                cosine = torch.nn.functional.cosine_similarity(predicted_delta[None], real_delta[None]).item()
                rows.append({"goal": goal, "control": control, "seed": seed, "model": model_name,
                             "actual_do_inventory_delta": do_count - base_count,
                             "pred_do_closer_to_real_do": bool(d_do < d_noop),
                             "pred_do_to_real_do_l2": float(d_do),
                             "pred_do_to_real_noop_l2": float(d_noop),
                             "real_action_delta_l2": float(torch.linalg.vector_norm(real_delta)),
                             "predicted_action_delta_l2": float(torch.linalg.vector_norm(predicted_delta)),
                             "action_delta_cosine": cosine})
                for step in range(pred.shape[2]):
                    delta = torch.linalg.vector_norm(pred[0, :, step].mean(dim=0) - pred[1, :, step].mean(dim=0))
                    horizon_rows.append({"goal": goal, "control": control, "seed": seed,
                                         "model": model_name, "predicted_horizon_step": step + 1,
                                         "predicted_do_noop_latent_delta_l2": float(delta)})
    out.mkdir(parents=True, exist_ok=True)
    path = out / "paired_latent_diagnostics.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    horizon_path = out / "paired_latent_horizon.csv"
    with horizon_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(horizon_rows[0])); writer.writeheader(); writer.writerows(horizon_rows)
    summary = {}
    for model in checkpoints:
        selected = [r for r in rows if r["model"] == model]
        successful = [r for r in selected if r["control"] == "successful"]
        failed = [r for r in selected if r["control"] == "failed"]
        summary[model] = {
            "successful_collection_controls": {
                "pred_do_closer_to_real_do_rate": float(np.mean([r["pred_do_closer_to_real_do"] for r in successful])),
                "mean_action_delta_cosine": float(np.mean([r["action_delta_cosine"] for r in successful])),
                "mean_real_action_delta_l2": float(np.mean([r["real_action_delta_l2"] for r in successful])),
                "mean_predicted_action_delta_l2": float(np.mean([r["predicted_action_delta_l2"] for r in successful]))},
            "failed_do_controls": {
                "mean_real_action_delta_l2": float(np.mean([r["real_action_delta_l2"] for r in failed])),
                "mean_predicted_action_delta_l2": float(np.mean([r["predicted_action_delta_l2"] for r in failed]))},
            "horizon_mean_action_delta_l2": {
                control: {str(step): float(np.mean([r["predicted_do_noop_latent_delta_l2"] for r in horizon_rows
                                                    if r["model"] == model and r["control"] == control
                                                    and r["predicted_horizon_step"] == step]))
                          for step in range(1, cfg["planning_horizon"] + 1)}
                for control in ("successful", "failed")}}
    (out / "paired_latent_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def train_rgb_baseline(data_path: Path, out: Path, epochs: int, seed: int, require_cuda: bool):
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA was required for the supervised RGB baseline")
    with np.load(data_path, allow_pickle=False) as z:
        frames = z["frames"].reshape(-1, *z["frames"].shape[2:])
        inv = z["inventory"]
        names = [str(x) for x in z["inventory_names"].tolist()]
        targets = np.stack((inv[:, :, names.index("wood")] > 0,
                            inv[:, :, names.index("stone")] > 0), axis=-1).reshape(-1, 2).astype(np.float32)
        goals = z["goal"].astype(int)
        groups = z["pair_ids"] if "pair_ids" in z.files else None
    train_eps, val_eps = episode_split(goals, seed, .2, groups)
    steps = frames.shape[0] // len(goals)
    train_ids = (train_eps[:, None] * steps + np.arange(steps)[None, :]).reshape(-1)
    val_ids = (val_eps[:, None] * steps + np.arange(steps)[None, :]).reshape(-1)

    cfg = json.loads((HERE / "shared_config.json").read_text())
    encoder = build_model("lewm", cfg).encoder.to(device)
    head = nn.Sequential(nn.LayerNorm(cfg["encoder_width"]), nn.Linear(cfg["encoder_width"], 64),
                         nn.GELU(), nn.Linear(64, 2)).to(device)
    optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(head.parameters()), lr=3e-4,
                                 weight_decay=1e-4)

    def batch(ids):
        x = torch.as_tensor(frames[ids].copy(), device=device).permute(0, 3, 1, 2)
        y = torch.as_tensor(targets[ids], device=device)
        z = encoder(x).last_hidden_state[:, 0]
        return head(z), y

    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        encoder.train(); head.train()
        order = rng.permutation(train_ids)
        for start in range(0, len(order), 128):
            logits, y = batch(order[start:start + 128])
            loss = F.binary_cross_entropy_with_logits(logits, y)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    encoder.eval(); head.eval()
    with torch.no_grad():
        logits, y = [], []
        for start in range(0, len(val_ids), 128):
            pred, truth = batch(val_ids[start:start + 128])
            logits.append(pred); y.append(truth)
        logits, y = torch.cat(logits), torch.cat(y)
        result = {"validation_bce": float(F.binary_cross_entropy_with_logits(logits, y)),
                  "validation_accuracy": float(((logits >= 0) == y.bool()).float().mean()),
                  "wood_accuracy": float(((logits[:, 0] >= 0) == y[:, 0].bool()).float().mean()),
                  "stone_accuracy": float(((logits[:, 1] >= 0) == y[:, 1].bool()).float().mean()),
                  "train_episodes": train_eps.tolist(), "validation_episodes": val_eps.tolist(),
                  "pair_grouped_split": groups is not None, "epochs": epochs,
                  "encoder": "scratch copy of shared patch-transformer RGB encoder"}
        pred, truth = logits >= 0, y.bool()
        for col, name in enumerate(("wood", "stone")):
            pos, neg = truth[:, col], ~truth[:, col]
            result[f"{name}_positive_recall"] = float(pred[pos, col].float().mean())
            result[f"{name}_negative_recall"] = float((~pred[neg, col]).float().mean())
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder": encoder.state_dict(), "head": head.state_dict(), "metrics": result}, out / "rgb_baseline.pt")
    (out / "rgb_baseline_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    task = None
    if os.environ.get("CLEARML_TASK_ID"):
        from clearml import Task
        task = Task.init(project_name="Craftax JEPA", task_name="craftax-diverse-head-repair",
                         reuse_last_task_id=True, auto_connect_frameworks=False)
    p = argparse.ArgumentParser()
    p.add_argument("--lewm-checkpoint", required=True)
    p.add_argument("--flow-jepa-checkpoint", required=True)
    p.add_argument("--out", type=Path, default=Path("runs/repair-experiment"))
    p.add_argument("--planner-episodes", type=int, default=20)
    p.add_argument("--rgb-epochs", type=int, default=30)
    p.add_argument("--head-epochs", type=int, default=80)
    p.add_argument("--latent-count", type=int, default=20)
    p.add_argument("--max-rollout-starts", type=int)
    p.add_argument("--skip-planner", action="store_true")
    p.add_argument("--require-cuda", action="store_true")
    args = p.parse_args()
    import torch
    args.require_cuda = args.require_cuda or bool(os.environ.get("CLEARML_TASK_ID"))
    print(json.dumps({"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                      "require_cuda": args.require_cuda}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    dataset_path = args.out / "labeled_goals_diverse.npz"
    report = collect(dataset_path, episodes=100, frames_per_episode=100,
                     seed=61023, diverse_background=True)
    if report["episode_split_rgb_overlap"]["exact_rgb_overlap_frames"] != 0:
        raise RuntimeError("diverse label data has exact RGB overlap across episode split")
    if task:
        task.upload_artifact("diverse_labeled_data", artifact_object=str(dataset_path), wait_on_upload=True)
        task.upload_artifact("diverse_labeled_data_report",
                             artifact_object=str(dataset_path.with_suffix(".json")), wait_on_upload=True)

    rgb_metrics = train_rgb_baseline(dataset_path, args.out / "rgb_baseline",
                                     args.rgb_epochs, 90210, args.require_cuda)

    checkpoints = {"lewm": args.lewm_checkpoint, "flow_jepa": args.flow_jepa_checkpoint}
    heads = {}
    for model_name, checkpoint in checkpoints.items():
        model_out = args.out / model_name
        train_goal_head(model_name, checkpoint, dataset_path, HERE / "shared_config.json",
                        model_out, epochs=args.head_epochs, seed=90210, predicted_samples=4,
                        max_rollout_starts=args.max_rollout_starts,
                        task=None, require_cuda=args.require_cuda)
        heads[model_name] = model_out / f"{model_name}_goal_head.pt"

    latent_diagnostic = paired_latent_diagnostics(checkpoints, heads, HERE / "shared_config.json",
                                                  args.out, args.require_cuda, args.latent_count)

    # Same held-out planner seeds and CEM budget for old mean scoring and the
    # proposed first-step score. The latter is a testable change, not assumed
    # to be better. Save both runs and their raw per-seed rows.
    reductions = () if args.skip_planner or args.planner_episodes <= 0 else ("mean", "first")
    for reduction in reductions:
        planner_args = SimpleNamespace(
            episodes=args.planner_episodes, planning_mode="equal_candidates",
            wallclock_budget_seconds=.1, eval_seed=82_001_000, model_seed=4300,
            episode_limit=32, context=2, horizon=8, candidates=64, iterations=3,
            elite_fraction=.125, alpha=.25, samples=4, score_reduction=reduction,
            oracle_min_success_rate=1.0, require_cuda=args.require_cuda,
            config=HERE / "shared_config.json", out=args.out / f"planner_{reduction}",
            checkpoints=checkpoints, heads=heads,
        )
        evaluate(planner_args, task=None)

    summary = {"dataset": report, "models": checkpoints, "scratch_rgb_baseline": rgb_metrics,
               "paired_latent_diagnostic": latent_diagnostic,
               "goal_head_metrics": {name: str(args.out / name / f"{name}_goal_head_metrics.json")
                                     for name in checkpoints},
               "planner_runs": list(reductions)}
    (args.out / "repair_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if task:
        task.upload_artifact("repair_summary", artifact_object=str(args.out / "repair_summary.json"),
                             wait_on_upload=True)
        task.upload_artifact("scratch_rgb_baseline", artifact_object=str(args.out / "rgb_baseline/rgb_baseline.pt"),
                             wait_on_upload=True)
        task.upload_artifact("paired_latent_summary", artifact_object=str(args.out / "paired_latent_summary.json"),
                             wait_on_upload=True)
        task.upload_artifact("paired_latent_rows", artifact_object=str(args.out / "paired_latent_diagnostics.csv"),
                             wait_on_upload=True)
        task.upload_artifact("paired_latent_horizon", artifact_object=str(args.out / "paired_latent_horizon.csv"),
                             wait_on_upload=True)
        for model_name in checkpoints:
            task.upload_artifact(f"{model_name}_goal_head",
                                 artifact_object=str(heads[model_name]), wait_on_upload=True)
            task.upload_artifact(f"{model_name}_goal_head_metrics",
                                 artifact_object=summary["goal_head_metrics"][model_name], wait_on_upload=True)
        for reduction in reductions:
            planner_dir = args.out / f"planner_{reduction}"
            for name in ("summary.json", "action_conditioning_diagnostics.json",
                         "action_conditioning_diagnostics.csv", "paired_goal_evaluation.csv"):
                path = planner_dir / name
                if path.exists():
                    task.upload_artifact(f"{reduction}_{name}", artifact_object=str(path), wait_on_upload=True)
        task.close()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
