"""Train frozen latent probes and measure transfer to predicted latent rollouts.

Labels are inventory-presence targets (wood >= 1, stone >= 1), with an
episode-level split.  The world models stay frozen throughout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from train_model import build_model, load_config


def episode_split(goals: np.ndarray, seed: int, val_fraction: float):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for goal in np.unique(goals):
        ids = np.flatnonzero(goals == goal)
        rng.shuffle(ids)
        n = max(1, round(len(ids) * val_fraction))
        val.extend(ids[:n].tolist())
        train.extend(ids[n:].tolist())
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


def predict_rollout(model, model_name, context_pixels, actions, cfg, device, samples=4):
    """Return predicted latent sequences (samples, horizon, latent)."""
    import torch
    import torch.nn.functional as F

    h, horizon = cfg["history_size"], cfg["planning_horizon"]
    pixels = torch.as_tensor(context_pixels, device=device).permute(0, 3, 1, 2).unsqueeze(0).unsqueeze(1)
    a = torch.as_tensor(actions, device=device, dtype=torch.long)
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
        acts = model.action_encoder(onehot.expand(samples, -1, -1))
        predicted = []
        for step in range(horizon):
            current_actions = torch.cat((acts[:, :h], acts[:, h:h + step]), dim=1)
            # Each recursive call uses the actions aligned with its latent history.
            n = current_actions.shape[1]
            start = max(0, n - h)
            next_latent = model.predict(ctx[:, -h:], current_actions[:, start:])[:, -1]
            ctx = torch.cat((ctx, next_latent[:, None]), dim=1)
            predicted.append(next_latent)
        return torch.stack(predicted, dim=1).cpu()


def metrics(logits, targets):
    import torch
    from torch.nn import functional as F

    pred = logits >= 0
    truth = targets.bool()
    return {
        "bce": float(F.binary_cross_entropy_with_logits(logits, targets.float())),
        "accuracy": float((pred == truth).float().mean()),
        "wood_accuracy": float((pred[:, 0] == truth[:, 0]).float().mean()),
        "stone_accuracy": float((pred[:, 1] == truth[:, 1]).float().mean()),
        "examples": int(targets.shape[0]),
    }


def run(model_name: str, checkpoint: Path, data: Path, config: Path, out: Path,
        epochs: int = 80, seed: int = 90210, val_fraction: float = .2,
        predicted_samples: int = 4, max_rollout_starts: int | None = None):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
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
    model = build_model(model_name, cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with np.load(data, allow_pickle=False) as z:
        frames = z["frames"]
        inventory = z["inventory"]
        names = [str(x) for x in z["inventory_names"].tolist()]
        goals = z["goal"].astype(int)
    targets = np.stack((inventory[:, :, names.index("wood")] > 0,
                        inventory[:, :, names.index("stone")] > 0), axis=-1).astype(np.float32)
    train_eps, val_eps = episode_split(goals, seed, val_fraction)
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
    starts = [(int(ep), int(t)) for ep in val_eps for t in range(len(frames[ep]) - cfg["history_size"] - cfg["planning_horizon"])]
    rng = np.random.default_rng(seed + 1)
    rng.shuffle(starts)
    if max_rollout_starts is not None:
        starts = starts[:max_rollout_starts]
    actions_all = np.load(data, allow_pickle=False)["actions"]
    for ep, t in starts:
        context = frames[ep, t:t + cfg["history_size"]]
        # Collection stores incoming action at index i; transitions from context's
        # final frame use the actions at t+history_size through t+history_size+horizon-1.
        a = actions_all[ep, t + cfg["history_size"]:t + cfg["history_size"] + cfg["planning_horizon"]]
        future = predict_rollout(model, model_name, context, a, cfg, device, predicted_samples)
        # Apply the same frozen head to all sampled latent paths, then average probabilities.
        with torch.no_grad():
            logits = head(future.to(device).reshape(-1, future.shape[-1])).reshape(
                future.shape[0], future.shape[1], 2
            )
            probs = torch.sigmoid(logits).mean(0)
        pred_logits.append(torch.logit(probs.clamp(1e-6, 1 - 1e-6)).cpu())
        pred_targets.append(torch.as_tensor(targets[ep, t + cfg["history_size"]:t + cfg["history_size"] + cfg["planning_horizon"]]))
    pred_logits_t = torch.cat(pred_logits)
    pred_targets_t = torch.cat(pred_targets)
    predicted_metrics = metrics(pred_logits_t, pred_targets_t)

    out.mkdir(parents=True, exist_ok=True)
    torch.save({"head": head.state_dict(), "target_names": ["wood_present", "stone_present"],
                "model": model_name, "seed": seed, "train_episode_ids": train_eps.tolist(),
                "validation_episode_ids": val_eps.tolist(), "world_model_checkpoint": str(checkpoint)},
               out / f"{model_name}_goal_head.pt")
    result = {"model": model_name, "world_model_checkpoint": str(checkpoint),
              "train_episodes": train_eps.tolist(), "validation_episodes": val_eps.tolist(),
              "target_names": ["wood_present", "stone_present"], "actual_latent_validation": actual_metrics,
              "predicted_latent_trajectory_validation": predicted_metrics,
              "predicted_samples_per_start": predicted_samples, "rollout_starts": len(starts),
              "seed": seed, "head_architecture": "LayerNorm -> Linear(64) -> GELU -> Linear(2)"}
    (out / f"{model_name}_goal_head_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("lewm", "flow_jepa"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/labeled_goals.npz"))
    p.add_argument("--config", type=Path, default=HERE / "shared_config.json")
    p.add_argument("--out", type=Path, default=Path("runs/lewm_flow_jepa/goal_heads"))
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--seed", type=int, default=90210)
    p.add_argument("--max-rollout-starts", type=int)
    a = p.parse_args()
    print(json.dumps(run(a.model, a.checkpoint, a.data, a.config, a.out, epochs=a.epochs,
                         seed=a.seed, max_rollout_starts=a.max_rollout_starts), indent=2))


if __name__ == "__main__":
    main()
