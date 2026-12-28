"""Read successful immediate collection from frozen predicted latent changes."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import jax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from craftax.craftax_classic.constants import Action
from mechanics_eval.scenarios import Engine, catalog, u8
from first_action_probe import randomize_background
from planning_eval import load_adapter


def collect_examples(adapter, engine, specs, base_seed, count, include_current=True):
    rows, features, labels = [], [], []
    cases = (("wood", "gather_wood", "success"), ("wood", "gather_empty", "failed"),
             ("stone", "gather_stone", "success"), ("stone", "gather_stone_no_tool", "failed"))
    actions = np.arange(17, dtype=np.int64)
    sequences = np.zeros((17, adapter.cfg["planning_horizon"]), np.int64)
    sequences[:, 0] = actions
    for goal, scenario, outcome in cases:
        for i in range(count):
            seed = base_seed + i
            state = randomize_background(engine.construct(specs[scenario], seed, context=2), seed)
            frame0 = u8(engine.render(state))
            key0 = jax.random.fold_in(jax.random.PRNGKey(seed), 0)
            _, base, _, _, _ = engine.step(key0, state, int(Action.NOOP.value))
            history = np.stack((frame0, u8(engine.render(base))))
            key = jax.random.fold_in(jax.random.PRNGKey(seed), 1)
            before = int(getattr(base.inventory, goal))
            target = []
            for action in actions:
                _, nxt, _, _, _ = engine.step(key, base, int(action))
                target.append(float(int(getattr(nxt.inventory, goal)) > before))
            predicted = adapter.predict(history, [0, 0], sequences, num_samples=4, sample_seed=seed)
            with torch.no_grad():
                pixels = torch.as_tensor(history.copy(), device=adapter.device).permute(0, 3, 1, 2).unsqueeze(0)
                current = adapter.model.encode({"pixels": pixels})["emb"]
                if current.ndim == 4:
                    current = current.squeeze(2)
                current = current[0, -1].expand(len(actions), -1)
            first = predicted[:, :, 0].mean(dim=1)
            delta = first - first[0:1]  # same-noise predicted NOOP reference, no action identity input
            feature = torch.cat((current, delta), dim=1) if include_current else delta
            features.extend(feature.cpu().numpy())
            labels.extend([[target[action] if goal == "wood" else 0.0,
                            target[action] if goal == "stone" else 0.0] for action in actions])
            for action in actions:
                rows.append({"goal": goal, "scenario": scenario, "outcome": outcome,
                             "seed": seed, "action": int(action), "action_name": Action(int(action)).name,
                             "actual_success": bool(target[action])})
    return np.asarray(features, np.float32), np.asarray(labels, np.float32), rows


def train_readout(features, labels, latent_dim, seed, epochs=120):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, 64), nn.GELU(), nn.Linear(64, 2))
    x, y = torch.as_tensor(features), torch.as_tensor(labels)
    positives = y.sum(dim=0).clamp(min=1)
    weights = ((len(y) - positives) / positives).clamp(min=1, max=100)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 256):
            ids = torch.as_tensor(order[start:start + 256])
            loss = F.binary_cross_entropy_with_logits(model(x[ids]), y[ids], pos_weight=weights)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return model.eval()


def evaluate_readout(model, features, labels, rows, goal):
    column = 0 if goal == "wood" else 1
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.as_tensor(features)))[:, column].numpy()
    action_scores = {}
    for i, row in enumerate(rows):
        action_scores.setdefault((row["scenario"], row["seed"]), {})[row["action"]] = float(probs[i])
    selected = [(i, row) for i, row in enumerate(rows) if row["goal"] == goal]
    succeeded = [i for i, row in selected if row["action"] == 5 and row["actual_success"]]
    failed_do = [i for i, row in selected if row["action"] == 5 and not row["actual_success"]]
    top1_by_outcome, state_groups = {"success": [], "failed": []}, {}
    for _, row in selected:
        state_groups.setdefault((row["scenario"], row["seed"]), []).append(row)
    for key, group in state_groups.items():
        scores = action_scores[key]
        outcome = group[0]["outcome"]
        top1_by_outcome[outcome].append(scores[5] > max(scores[a] for a in range(17) if a != 5))
    return {"goal": goal,
            "successful_do_recall_at_0.5": float(np.mean([probs[i] >= .5 for i in succeeded])) if succeeded else None,
            "failed_do_false_positive_rate_at_0.5": float(np.mean([probs[i] >= .5 for i in failed_do])) if failed_do else None,
            "successful_do_strict_top1_rate_all_actions": float(np.mean(top1_by_outcome["success"])),
            "failed_do_strict_top1_rate_all_actions": float(np.mean(top1_by_outcome["failed"])),
            "do_strict_top1_rate_all_actions": float(np.mean(top1_by_outcome["success"] + top1_by_outcome["failed"])),
            "states": len(state_groups), "successful_do_examples": len(succeeded), "failed_do_examples": len(failed_do)}


def run(model_name, checkpoint, head, output, train_count=5, eval_count=20,
        require_cuda=False, epochs=120, eval_seed=97_000_000, include_current=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA required for action-effect readout")
    adapter = load_adapter(model_name, checkpoint, head, HERE / "shared_config.json", device)
    engine, specs = Engine(), {s.name: s for s in catalog()}
    train_x, train_y, train_rows = collect_examples(adapter, engine, specs, 95_000_000, train_count, include_current)
    eval_x, eval_y, eval_rows = collect_examples(adapter, engine, specs, eval_seed, eval_count, include_current)
    readout = train_readout(train_x, train_y, train_x.shape[1], 711, epochs)
    metrics = {goal: evaluate_readout(readout, eval_x, eval_y, eval_rows, goal) for goal in ("wood", "stone")}
    output.parent.mkdir(parents=True, exist_ok=True)
    input_desc = "current latent + predicted first-step action delta" if include_current else "predicted first-step action delta only"
    torch.save({"readout": readout.state_dict(), "input": input_desc,
                "action_id_input": False, "world_model": model_name, "train_seed_range": [95_000_000, 95_000_000 + train_count - 1],
                "eval_seed_range": [eval_seed, eval_seed + eval_count - 1]}, output.with_suffix(".pt"))
    result = {"model": model_name, "input": ("current latent + predicted first-step latent minus same-noise predicted NOOP latent"
                                               if include_current else "predicted first-step latent minus same-noise predicted NOOP latent"),
              "action_id_input": False, "labels": "simulator inventory increase only",
              "train_examples": len(train_x), "eval_examples": len(eval_x), "metrics": metrics}
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    with output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(eval_rows[0]) + ["predicted_success_probability"])
        writer.writeheader()
        with torch.no_grad():
            probs = torch.sigmoid(readout(torch.as_tensor(eval_x))).numpy()
        for row, probability in zip(eval_rows, probs):
            column = 0 if row["goal"] == "wood" else 1
            writer.writerow({**row, "predicted_success_probability": float(probability[column])})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("lewm", "flow_jepa"), required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--out", type=Path, default=Path("runs/repair-paired/action_effect_readout"))
    p.add_argument("--train-count", type=int, default=5)
    p.add_argument("--eval-count", type=int, default=20)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--eval-seed", type=int, default=97_000_000)
    p.add_argument("--delta-only", action="store_true")
    p.add_argument("--require-cuda", action="store_true")
    a = p.parse_args()
    print(json.dumps(run(a.model, a.checkpoint, a.head, a.out, a.train_count, a.eval_count,
                         a.require_cuda, a.epochs, a.eval_seed, not a.delta_only), indent=2))


if __name__ == "__main__":
    main()
