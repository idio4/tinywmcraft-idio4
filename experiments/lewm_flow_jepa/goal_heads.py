"""Train frozen latent probes and measure transfer to predicted latent rollouts.

Labels are inventory-presence targets (wood >= 1, stone >= 1), with an
episode-level split.  The world models stay frozen throughout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from train_model import build_model, load_config


def episode_split(goals: np.ndarray, seed: int, val_fraction: float, groups=None):
    rng = np.random.default_rng(seed)
    train, val = [], []
    groups = np.arange(len(goals)) if groups is None else np.asarray(groups)
    for goal in np.unique(goals):
        group_ids = np.unique(groups[goals == goal])
        rng.shuffle(group_ids)
        n = max(1, round(len(group_ids) * val_fraction))
        val_groups = set(group_ids[:n].tolist())
        val.extend(np.flatnonzero((goals == goal) & np.isin(groups, list(val_groups))).tolist())
        train.extend(np.flatnonzero((goals == goal) & ~np.isin(groups, list(val_groups))).tolist())
    return np.asarray(sorted(train)), np.asarray(sorted(val))


class GoalHead:
    @staticmethod
    def build(dim: int):
        import torch.nn as nn
        return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 2))


def batch_encode(model, frames, device):
    import torch
    from torch.nn import functional as F

    result = []
    for start in range(0, len(frames), 64):
        x = torch.as_tensor(frames[start:start + 64], device=device).permute(0, 1, 4, 2, 3).contiguous()
        with torch.no_grad():
            emb = model.encode({"pixels": x})["emb"]
        if emb.ndim == 4:
            emb = emb.squeeze(2)
        result.append(emb.cpu())
    return torch.cat(result)


def rollout_action_windows(actions, history_size: int, horizon: int):
    """Split aligned context/future actions for each prediction step."""
    actions = np.asarray(actions)
    expected = history_size + horizon - 1
    if actions.shape[-1] != expected:
        raise ValueError(f"expected {expected} aligned actions, got {actions.shape[-1]}")
    lewm = [actions[..., start:start + history_size] for start in range(horizon)]
    flow = actions[..., history_size - 1:history_size - 1 + horizon]
    return lewm, flow


def predict_rollout(model, model_name, context_pixels, actions, cfg, device, samples=4):
    """Return predicted latent sequences (samples, horizon, latent)."""
    import torch
    import torch.nn.functional as F

    h, horizon = cfg["history_size"], cfg["planning_horizon"]
    pixels = torch.as_tensor(context_pixels, device=device).permute(0, 3, 1, 2).unsqueeze(0).unsqueeze(1)
    lewm_windows, flow_actions = rollout_action_windows(actions, h, horizon)
    selected = flow_actions if model_name == "flow_jepa" else np.asarray(actions)
    a = torch.as_tensor(selected, device=device, dtype=torch.long)
    onehot = F.one_hot(a, cfg["action_count"]).float().unsqueeze(0)
    with torch.no_grad():
        ctx = model.encode({"pixels": pixels[:, 0]})["emb"]
        if ctx.ndim == 4:
            ctx = ctx.squeeze(2)
        if model_name == "flow_jepa":
            acts = model.action_encoder(onehot.expand(samples, -1, -1))
            hist = ctx.expand(samples, -1, -1).unsqueeze(2)
            futures = model.predict(hist, acts, horizon=horizon)
            return futures.squeeze(2).cpu()
        ctx = ctx.expand(samples, -1, -1).clone()
        predicted = []
        for step in range(horizon):
            aligned = torch.as_tensor(lewm_windows[step], device=device, dtype=torch.long)
            aligned = F.one_hot(aligned, cfg["action_count"]).float().expand(samples, -1, -1)
            aligned = model.action_encoder(aligned)
            next_latent = model.predict(ctx[:, -h:], aligned)[:, -1]
            ctx = torch.cat((ctx, next_latent[:, None]), dim=1)
            predicted.append(next_latent)
        return torch.stack(predicted, dim=1).cpu()


def metrics(logits, targets):
    import torch
    from torch.nn import functional as F

    pred = logits >= 0
    truth = targets.bool()
    result = {
        "bce": float(F.binary_cross_entropy_with_logits(logits, targets.float())),
        "accuracy": float((pred == truth).float().mean()),
        "examples": int(targets.shape[0]),
    }
    for column, name in enumerate(("wood", "stone")):
        positives = truth[:, column]
        negatives = ~positives
        result[f"{name}_positive_count"] = int(positives.sum())
        result[f"{name}_negative_count"] = int(negatives.sum())
        result[f"{name}_positive_recall"] = (
            float(pred[positives, column].float().mean()) if bool(positives.any()) else None
        )
        result[f"{name}_negative_recall"] = (
            float((~pred[negatives, column]).float().mean()) if bool(negatives.any()) else None
        )
        result[f"{name}_accuracy"] = float((pred[:, column] == truth[:, column]).float().mean())
    return result


def local_copy(path: str | Path) -> Path:
    value = str(path)
    if "://" not in value:
        return Path(value)
    from clearml import StorageManager
    result = StorageManager.get_local_copy(remote_url=value)
    if not result:
        raise RuntimeError(f"ClearML could not retrieve {value}")
    return Path(result)


def run(model_name: str, checkpoint: str | Path, data: str | Path, config: Path, out: Path,
        epochs: int = 80, seed: int = 90210, val_fraction: float = .2,
        predicted_samples: int = 4, max_rollout_starts: int | None = None, task=None,
        require_cuda: bool = False):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    checkpoint_path = local_copy(checkpoint)
    data_path = local_copy(data)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if ckpt.get("metadata", {}).get("model") != model_name:
        raise ValueError(f"checkpoint model {ckpt.get('metadata', {}).get('model')!r} does not match {model_name!r}")
    model_cfg = ckpt["metadata"]["config"]
    requested_cfg = json.loads(config.read_text())
    shape_keys = ("history_size", "planning_horizon", "image_size", "patch_size",
                  "encoder_width", "encoder_depth", "latent_dim", "action_count",
                  "predictor_depth", "predictor_heads", "predictor_dim_head",
                  "predictor_mlp_dim")
    mismatches = [k for k in shape_keys if model_cfg.get(k) != requested_cfg.get(k)]
    if mismatches:
        raise ValueError(f"goal-head config differs from checkpoint architecture: {mismatches}")
    cfg = model_cfg
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA was required for goal-head training, but it is unavailable")
    model = build_model(model_name, cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with np.load(data_path, allow_pickle=False) as z:
        frames = z["frames"]
        inventory = z["inventory"]
        names = [str(x) for x in z["inventory_names"].tolist()]
        goals = z["goal"].astype(int)
        groups = z["pair_ids"] if "pair_ids" in z.files else None
        actions_all = z["actions"]
    targets = np.stack((inventory[:, :, names.index("wood")] > 0,
                        inventory[:, :, names.index("stone")] > 0), axis=-1).astype(np.float32)
    train_eps, val_eps = episode_split(goals, seed, val_fraction, groups)
    latent_rows = []
    for ep in range(len(frames)):
        emb = batch_encode(model, frames[ep:ep + 1], device)[0]
        latent_rows.append(emb)
    latent = torch.stack(latent_rows)
    head = GoalHead.build(latent.shape[-1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    xtrain = latent[train_eps].reshape(-1, latent.shape[-1]).to(device)
    ytrain = torch.as_tensor(targets[train_eps].reshape(-1, 2), device=device)
    xv = latent[val_eps].reshape(-1, latent.shape[-1]).to(device)
    yv = torch.as_tensor(targets[val_eps].reshape(-1, 2), device=device)
    for _ in range(epochs):
        head.train()
        logits = head(xtrain)
        loss = F.binary_cross_entropy_with_logits(logits, ytrain)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        actual_logits = head(xv)
    actual_metrics = metrics(actual_logits, yv)

    # Evaluate each held-out episode from a 2-frame context, with 8 future actions.
    pred_logits, pred_targets = [], []
    h, horizon = cfg["history_size"], cfg["planning_horizon"]
    starts = [(int(ep), int(t)) for ep in val_eps for t in range(len(frames[ep]) - h - horizon)]
    rng = np.random.default_rng(seed + 1)
    rng.shuffle(starts)
    if max_rollout_starts is not None:
        starts = starts[:max_rollout_starts]
    for ep, t in starts:
        context = frames[ep, t:t + h]
        # Include the action into the last context frame, then all future actions.
        # For H=2, indices t+1 through t+9 align two context states to 8 outputs.
        a = actions_all[ep, t + 1:t + h + horizon]
        future = predict_rollout(model, model_name, context, a, cfg, device, predicted_samples)
        # Apply the same frozen head to all sampled latent paths, then average probabilities.
        with torch.no_grad():
            logits = head(future.to(device).reshape(-1, future.shape[-1])).reshape(
                future.shape[0], future.shape[1], 2
            )
            probs = torch.sigmoid(logits).mean(0)
        pred_logits.append(torch.logit(probs.clamp(1e-6, 1 - 1e-6)).cpu())
        pred_targets.append(torch.as_tensor(targets[ep, t + h:t + h + horizon]))
    pred_logits_t = torch.cat(pred_logits)
    pred_targets_t = torch.cat(pred_targets)
    predicted_metrics = metrics(pred_logits_t, pred_targets_t)

    out.mkdir(parents=True, exist_ok=True)
    torch.save({"head": head.state_dict(), "target_names": ["wood_present", "stone_present"],
                "model": model_name, "seed": seed, "train_episode_ids": train_eps.tolist(),
                "validation_episode_ids": val_eps.tolist(), "world_model_checkpoint": str(checkpoint),
                "epochs": epochs, "validation_fraction": val_fraction,
                "predicted_samples": predicted_samples, "rollout_starts": len(starts),
                "head_architecture": "LayerNorm -> Linear(64) -> GELU -> Linear(2)"},
               out / f"{model_name}_goal_head.pt")
    result = {"model": model_name, "world_model_checkpoint": str(checkpoint),
              "train_episodes": train_eps.tolist(), "validation_episodes": val_eps.tolist(),
              "target_names": ["wood_present", "stone_present"], "actual_latent_validation": actual_metrics,
              "predicted_latent_trajectory_validation": predicted_metrics,
              "predicted_samples_per_start": predicted_samples, "rollout_starts": len(starts),
              "seed": seed, "head_architecture": "LayerNorm -> Linear(64) -> GELU -> Linear(2)"}
    (out / f"{model_name}_goal_head_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    if task:
        for key, value in (("goal_head", str(out / f"{model_name}_goal_head.pt")),
                           ("goal_head_metrics", str(out / f"{model_name}_goal_head_metrics.json"))):
            if not task.upload_artifact(key, artifact_object=value, wait_on_upload=True):
                raise RuntimeError(f"ClearML failed to upload {key}")
        logger = task.get_logger()
        for split_name, split_metrics in (("actual_latent_validation", actual_metrics),
                                          ("predicted_latent_trajectory_validation", predicted_metrics)):
            for key, value in split_metrics.items():
                if isinstance(value, (int, float)):
                    logger.report_scalar(split_name, key, value, iteration=0)
        task.close()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("lewm", "flow_jepa"), required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="data/labeled_goals.npz")
    p.add_argument("--config", type=Path, default=HERE / "shared_config.json")
    p.add_argument("--out", type=Path, default=Path("runs/lewm_flow_jepa/goal_heads"))
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--seed", type=int, default=90210)
    p.add_argument("--max-rollout-starts", type=int)
    p.add_argument("--predicted-samples", type=int, default=4)
    p.add_argument("--require-cuda", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--clearml", action="store_true")
    task = None
    if "--clearml" in sys.argv or os.environ.get("CLEARML_TASK_ID"):
        from clearml import Task
        task = Task.init(
            project_name="Craftax JEPA",
            task_name="craftax-goal-head",
            reuse_last_task_id=bool(os.environ.get("CLEARML_TASK_ID")),
            auto_connect_frameworks=False,
            auto_connect_arg_parser=True,
        )
    a = p.parse_args()
    print(json.dumps(run(a.model, a.checkpoint, a.data, a.config, a.out, epochs=a.epochs,
                         seed=a.seed, max_rollout_starts=a.max_rollout_starts,
                         predicted_samples=a.predicted_samples, task=task,
                         require_cuda=a.require_cuda or (task is not None and not a.allow_cpu)), indent=2))


if __name__ == "__main__":
    main()
