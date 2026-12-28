"""Matched interaction-effect fine-tuning for LeWM and Flow-JEPA."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from craftax.craftax_classic.constants import Action, BlockType as B
from craftax.craftax_classic.envs.craftax_state import Inventory
from mechanics_eval.scenarios import Engine, catalog, u8
from first_action_probe import randomize_background, run as run_action_probe
from goal_heads import local_copy
from planning_eval import evaluate, inventory_goal_index, load_adapter
from train_model import build_model
from counterfactual_finetune import encode_cached, trainable_params, grad_norm

CASES = ("wood", "stone")
DIRECTIONS = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}


def _inventory_values(inventory):
    return {name: int(getattr(inventory, name)) for name in inventory.__dataclass_fields__}


def _set_inventory(state, **updates):
    values = _inventory_values(state.inventory)
    values.update(updates)
    return state.replace(inventory=Inventory(**values))


def _matched_states(engine, specs, goal, seed, facing):
    """Return valid/invalid twins whose only state change is tile or pickaxe."""
    spec = specs["gather_wood" if goal == "wood" else "gather_stone"]
    state = randomize_background(engine.construct(spec, seed, context=2), seed)
    dr, dc = DIRECTIONS[facing]
    target = (32 + dr, 32 + dc)
    grid = state.map
    for rr, cc in DIRECTIONS.values():
        grid = grid.at[32 + rr, 32 + cc].set(B.GRASS.value)
    if goal == "wood":
        valid_map = grid.at[target[0], target[1]].set(B.TREE.value)
        invalid_map = grid.at[target[0], target[1]].set(B.GRASS.value)
        valid = state.replace(map=valid_map, player_direction=facing)
        invalid = state.replace(map=invalid_map, player_direction=facing)
        # Exactly one map cell differs; all non-map state is identical.
        difference = np.asarray(valid.map) != np.asarray(invalid.map)
        assert int(difference.sum()) == 1 and bool(difference[target])
        assert _inventory_values(valid.inventory) == _inventory_values(invalid.inventory)
        changed_feature = "adjacent_tree_vs_grass"
    else:
        stone_map = grid.at[target[0], target[1]].set(B.STONE.value)
        valid = state.replace(map=stone_map, player_direction=facing)
        invalid = state.replace(map=stone_map, player_direction=facing)
        valid = _set_inventory(valid, wood_pickaxe=1)
        invalid = _set_inventory(invalid, wood_pickaxe=0)
        assert np.array_equal(np.asarray(valid.map), np.asarray(invalid.map))
        valid_inv, invalid_inv = _inventory_values(valid.inventory), _inventory_values(invalid.inventory)
        differing = {key for key in valid_inv if valid_inv[key] != invalid_inv[key]}
        assert differing == {"wood_pickaxe"} and valid_inv["wood_pickaxe"] == 1 and invalid_inv["wood_pickaxe"] == 0
        changed_feature = "wood_pickaxe_presence"
    return (valid, invalid), target, changed_feature


def collect_matched_pairs(pairs_per_goal: int, seed_base: int, horizon: int = 8):
    """Collect paired valid/invalid action branches with common simulator randomness."""
    import jax

    engine = Engine()
    specs = {spec.name: spec for spec in catalog()}
    pair_count = pairs_per_goal * len(CASES)
    contexts = np.empty((pair_count, 2, 2, 63, 63, 3), np.uint8)
    branches = np.empty((pair_count, 2, 17, horizon, 63, 63, 3), np.uint8)
    labels = np.zeros((pair_count, 2, 17, 2), np.float32)
    records = []
    pair_index = 0
    for goal_index, goal in enumerate(CASES):
        for i in range(pairs_per_goal):
            seed = seed_base + goal_index * pairs_per_goal + i
            facing = 1 + (i % 4)
            states, target_pos, changed_feature = _matched_states(engine, specs, goal, seed, facing)
            root_key = jax.random.PRNGKey(seed + 500_000)
            for condition, state in enumerate(states):  # condition 0 is valid, 1 is invalid
                contexts[pair_index, condition, 0] = u8(engine.render(state))
                _, base, _, _, _ = engine.step(jax.random.fold_in(root_key, 0), state, Action.NOOP.value)
                contexts[pair_index, condition, 1] = u8(engine.render(base))
                before = {name: int(getattr(base.inventory, name)) for name in ("wood", "stone")}
                for action in range(17):
                    branch_state = base
                    for step in range(horizon):
                        current_action = action if step == 0 else Action.NOOP.value
                        key = jax.random.fold_in(root_key, step + 1)
                        _, branch_state, _, _, _ = engine.step(key, branch_state, int(current_action))
                        branches[pair_index, condition, action, step] = u8(engine.render(branch_state))
                        if step == 0:
                            for column, item in enumerate(("wood", "stone")):
                                labels[pair_index, condition, action, column] = float(
                                    int(getattr(branch_state.inventory, item)) > before[item]
                                )
            goal_col = 0 if goal == "wood" else 1
            if labels[pair_index, 0, int(Action.DO.value), goal_col] != 1:
                raise RuntimeError(f"valid {goal} DO failed for matched seed {seed}")
            if labels[pair_index, 1, int(Action.DO.value), goal_col] != 0:
                raise RuntimeError(f"invalid {goal} DO succeeded for matched seed {seed}")
            records.append({"pair_id": pair_index, "goal": goal, "seed": seed, "facing": facing,
                            "changed_feature": changed_feature, "success_condition_index": 0,
                            "failed_condition_index": 1, "target_row": target_pos[0],
                            "target_col": target_pos[1]})
            pair_index += 1
            interval = max(1, pairs_per_goal // 4)
            if i == 0 or (i + 1) % interval == 0 or i + 1 == pairs_per_goal:
                print(json.dumps({"phase": "matched_collection", "goal": goal,
                                  "completed_pairs": i + 1, "total_pairs": pairs_per_goal,
                                  "states": pair_index * 2, "branches": pair_index * 2 * 17}), flush=True)

    context_hashes = {hashlib.sha256(frame.tobytes()).digest() for frame in contexts.reshape(-1, 63, 63, 3)}
    branch_hashes = {hashlib.sha256(frame.tobytes()).digest() for frame in branches.reshape(-1, 63, 63, 3)}
    reports = {}
    for goal_index, goal in enumerate(CASES):
        subset = [idx for idx, record in enumerate(records) if record["goal"] == goal]
        reports[goal] = {"pairs": len(subset), "success_do": int(labels[subset, 0, 5, goal_index].sum()),
                         "failed_do": int(labels[subset, 1, 5, goal_index].sum()),
                         "facing_counts": {str(f): sum(records[idx]["facing"] == f for idx in subset)
                                           for f in range(1, 5)}}
    report = {"pairs": pair_count, "contexts": pair_count * 2,
              "branch_frames": int(pair_count * 2 * 17 * horizon),
              "unique_context_rgb": len(context_hashes), "unique_branch_rgb": len(branch_hashes),
              "goals": reports, "pair_seed_range": [seed_base, seed_base + pair_count - 1],
              "pair_randomness": "same background, facing, timestep, context/action PRNG keys within each valid/invalid twin"}
    return contexts, branches, labels, records, report


def _native_loss(model, model_name, ctx, target, step_seed):
    import torch
    import torch.nn.functional as F

    batch, action_count, horizon, dim = target.shape
    action_ids = torch.arange(action_count, device=ctx.device).view(1, action_count, 1).expand(batch, -1, -1)
    context = ctx[:, None].expand(-1, action_count, -1, -1).reshape(batch * action_count, ctx.shape[1], dim)
    if model_name == "lewm":
        aligned = torch.cat((torch.zeros_like(action_ids[:, :, :1]), action_ids[:, :, :1]), dim=2)
        onehot = F.one_hot(aligned, 17).float().reshape(batch * action_count, 2, 17)
        action_emb = model.action_encoder(onehot)
        prediction = model.predict(context, action_emb).reshape(batch, action_count, 2, dim)
        target_short = torch.stack((ctx[:, 1, None, :].expand(-1, action_count, -1), target[:, :, 0]), dim=2)
        return F.mse_loss(prediction, target_short)

    sequence = torch.zeros((batch, action_count, horizon), dtype=torch.long, device=ctx.device)
    sequence[:, :, 0] = action_ids[:, :, 0]
    act = F.one_hot(sequence, 17).float().reshape(batch * action_count, horizon, 17)
    act_emb = model.action_encoder(act)
    history = context.unsqueeze(2)
    target_4d = target.reshape(batch * action_count, horizon, 1, dim)
    generator = torch.Generator(device=ctx.device).manual_seed(step_seed)
    noise = torch.randn(target_4d.shape, device=ctx.device, dtype=target_4d.dtype, generator=generator)
    flow_source = model._flow_source_from_noise(history, noise)
    t = torch.rand(batch * action_count, device=ctx.device, generator=generator)
    t_view = t.view(-1, 1, 1, 1)
    noisy = (1 - t_view) * flow_source + t_view * target_4d
    target_velocity = target_4d - flow_source
    pred_velocity = model.predictor(noisy, history, act_emb, t)
    pred_velocity = model._apply_token_module(model.pred_proj, pred_velocity)
    return F.mse_loss(pred_velocity, target_velocity)


def interaction_loss(model, model_name, context_pairs, target_pairs, step_seed):
    """Match valid and failed DO−NOOP effects and their between-twin contrast."""
    import torch
    import torch.nn.functional as F

    pair_count, condition_count, history_size, dim = context_pairs.shape
    horizon = target_pairs.shape[3]
    if condition_count != 2 or history_size != 2:
        raise ValueError("interaction loss expects valid/failed twin pairs with two-frame context")
    # Each condition gets NOOP and DO futures; action order is [NOOP, DO].
    repeated_context = context_pairs[:, :, None].expand(-1, -1, 2, -1, -1).reshape(
        pair_count * 4, history_size, dim
    )
    history = repeated_context.unsqueeze(2)

    if model_name == "lewm":
        # LeWM's autoregressive prediction consumes aligned context actions [NOOP, action].
        lewm_sequences = torch.tensor([[0, 0], [0, int(Action.DO.value)]],
                                      device=context_pairs.device, dtype=torch.long)
        act = F.one_hot(lewm_sequences, 17).float()[None, None].expand(
            pair_count, 2, -1, -1, -1
        ).reshape(pair_count * 4, 2, 17)
        embedded = model.action_encoder(act)
        next_z = model.predict(repeated_context, embedded)[:, -1].reshape(pair_count, 2, 2, dim)
        predicted_delta = next_z[:, :, 1] - next_z[:, :, 0]
    else:
        action_sequences = torch.zeros((2, horizon), dtype=torch.long, device=context_pairs.device)
        action_sequences[1, 0] = int(Action.DO.value)
        action_onehot = F.one_hot(action_sequences, 17).float()
        action_onehot = action_onehot[None, None].expand(pair_count, 2, -1, -1, -1).reshape(
            pair_count * 4, horizon, 17
        )
        action_emb = model.action_encoder(action_onehot)
        # One noise path is shared across valid/failed states and DO/NOOP; gradients
        # pass through all Euler steps in model.predict, with no clean target input.
        generator = torch.Generator(device=context_pairs.device).manual_seed(step_seed)
        base_noise = torch.randn((pair_count, horizon, 1, dim), device=context_pairs.device,
                                 dtype=context_pairs.dtype, generator=generator)
        noise = base_noise[:, None, None].expand(-1, 2, 2, -1, -1, -1).reshape(
            pair_count * 4, horizon, 1, dim
        )
        predicted = model.predict(history, action_emb, horizon=horizon, noise=noise)
        first = predicted[:, 0, 0].reshape(pair_count, 2, 2, dim)
        predicted_delta = first[:, :, 1] - first[:, :, 0]

    actual_delta = target_pairs[:, :, int(Action.DO.value), 0] - target_pairs[:, :, int(Action.NOOP.value), 0]
    match = F.mse_loss(predicted_delta, actual_delta)
    predicted_contrast = predicted_delta[:, 0] - predicted_delta[:, 1]
    actual_contrast = actual_delta[:, 0] - actual_delta[:, 1]
    contrast = F.mse_loss(predicted_contrast, actual_contrast)
    return match + contrast, {"match_loss": match, "contrast_loss": contrast,
                              "predicted_delta": predicted_delta, "actual_delta": actual_delta}


def fit_pair_arm(model_name, initial, model_cfg, ctx, target, pair_records, out, *, use_interaction,
                 steps, pair_batch_size, seed, lr=5e-5):
    import torch

    torch.manual_seed(seed)
    model = build_model(model_name, model_cfg).to(ctx.device)
    model.load_state_dict(initial)
    model.eval()
    params = trainable_params(model)
    per_goal = sum(record["goal"] == "wood" for record in pair_records)
    wood_ids = torch.as_tensor([i for i, record in enumerate(pair_records) if record["goal"] == "wood"],
                               device=ctx.device)
    stone_ids = torch.as_tensor([i for i, record in enumerate(pair_records) if record["goal"] == "stone"],
                                device=ctx.device)
    rep_ids = torch.as_tensor([0, 1, per_goal, per_goal + 1], device=ctx.device)
    native_ctx = ctx[rep_ids].reshape(-1, ctx.shape[2], ctx.shape[3])
    native_target = target[rep_ids].reshape(-1, 17, target.shape[3], target.shape[4])
    native0 = _native_loss(model, model_name, native_ctx, native_target, seed)
    interaction0, interaction_parts = interaction_loss(model, model_name, ctx[rep_ids], target[rep_ids], seed + 777)
    native_norm = grad_norm(native0, params, retain_graph=True)
    interaction_norm = grad_norm(interaction0, params)
    interaction_weight = float((.25 * native_norm / interaction_norm.clamp(min=1e-12)).clamp(.1, 100_000).item())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    rng = torch.Generator(device=ctx.device).manual_seed(seed + 2000)
    logs = []
    scaled_ratio = float(interaction_weight * interaction_norm / native_norm.clamp(min=1e-12)) if use_interaction else 0.0

    def sample_pairs():
        n_each = pair_batch_size // 2
        if pair_batch_size % 2:
            raise ValueError("pair_batch_size must be even to keep wood/stone balanced")
        wi = torch.randperm(len(wood_ids), device=ctx.device, generator=rng)[:n_each]
        si = torch.randperm(len(stone_ids), device=ctx.device, generator=rng)[:n_each]
        return torch.cat((wood_ids[wi], stone_ids[si]))

    for step in range(steps):
        pair_ids = sample_pairs()
        pair_ctx, pair_target = ctx[pair_ids], target[pair_ids]
        flat_ctx = pair_ctx.reshape(-1, ctx.shape[2], ctx.shape[3])
        flat_target = pair_target.reshape(-1, 17, target.shape[3], target.shape[4])
        native = _native_loss(model, model_name, flat_ctx, flat_target, seed + step * 31)
        if use_interaction:
            extra, parts = interaction_loss(model, model_name, pair_ctx, pair_target, seed + step * 31 + 1_000_003)
            loss = native + interaction_weight * extra
        else:
            extra = native.new_zeros(())
            parts = {"match_loss": native.new_zeros(()), "contrast_loss": native.new_zeros(())}
            loss = native
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            row = {"step": step + 1, "native_loss": float(native.detach()),
                   "interaction_match_loss": (float(parts["match_loss"].detach()) if use_interaction else None),
                   "interaction_contrast_loss": (float(parts["contrast_loss"].detach()) if use_interaction else None),
                   "interaction_loss": (float(extra.detach()) if use_interaction else None),
                   "combined_loss": float(loss.detach()),
                   "interaction_weight": interaction_weight,
                   "initial_native_grad_norm": float(native_norm),
                   "initial_interaction_grad_norm": float(interaction_norm),
                   "scaled_interaction_to_native_grad_ratio": scaled_ratio}
            logs.append(row)
            print(json.dumps({"phase": "interaction_finetune", "model": model_name,
                              "arm": "interaction" if use_interaction else "native_only", **row}), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "metadata": {"model": model_name, "config": model_cfg,
                "interaction_variant": "interaction" if use_interaction else "native_only",
                "updates": steps, "interaction_weight": interaction_weight,
                "encoder_projector_frozen": True}}, out / f"{model_name}.pt")
    (out / "training_metrics.json").write_text(json.dumps(logs, indent=2) + "\n")
    return model, interaction_weight, logs


def _effect_rows(model, model_name, ctx, target, records, arm, seed):
    import torch
    import torch.nn.functional as F

    rows = []
    with torch.no_grad():
        for start in range(0, len(records), 4):
            pair_ctx, pair_target = ctx[start:start + 4], target[start:start + 4]
            _, parts = interaction_loss(model, model_name, pair_ctx, pair_target, seed + start)
            pred_delta, true_delta = parts["predicted_delta"], parts["actual_delta"]
            err = torch.linalg.vector_norm(pred_delta - true_delta, dim=-1)
            cosine = F.cosine_similarity(pred_delta, true_delta, dim=-1)
            pred_norm = torch.linalg.vector_norm(pred_delta, dim=-1)
            true_norm = torch.linalg.vector_norm(true_delta, dim=-1)
            predicted_contrast = pred_delta[:, 0] - pred_delta[:, 1]
            actual_contrast = true_delta[:, 0] - true_delta[:, 1]
            contrast_error = torch.linalg.vector_norm(predicted_contrast - actual_contrast, dim=-1)
            contrast_cosine = F.cosine_similarity(predicted_contrast, actual_contrast, dim=-1)
            for b in range(len(pair_ctx)):
                rec = records[start + b]
                for condition, label in ((0, "valid"), (1, "invalid")):
                    rows.append({"model": model_name, "arm": arm, "goal": rec["goal"],
                                 "seed": rec["seed"], "pair_id": rec["pair_id"],
                                 "facing": rec["facing"], "condition": label,
                                 "do_success": bool(rec["goal"] == "wood" and condition == 0 or
                                                     rec["goal"] == "stone" and condition == 0),
                                 "real_delta_l2": float(true_norm[b, condition]),
                                 "predicted_delta_l2": float(pred_norm[b, condition]),
                                 "delta_l2_error": float(err[b, condition]),
                                 "delta_cosine": float(cosine[b, condition]),
                                 "paired_contrast_l2_error": float(contrast_error[b]),
                                 "paired_contrast_cosine": float(contrast_cosine[b])})
    summary = {}
    for goal in CASES:
        summary[goal] = {}
        for condition in ("valid", "invalid"):
            selected = [row for row in rows if row["goal"] == goal and row["condition"] == condition]
            summary[goal][condition] = {key: float(np.mean([row[key] for row in selected]))
                for key in ("real_delta_l2", "predicted_delta_l2", "delta_l2_error", "delta_cosine")}
        valid = torch.as_tensor([r["delta_cosine"] for r in rows if r["goal"] == goal and r["condition"] == "valid"])
        invalid = torch.as_tensor([r["delta_cosine"] for r in rows if r["goal"] == goal and r["condition"] == "invalid"])
        summary[goal]["valid_minus_invalid_mean_cosine"] = float(valid.mean() - invalid.mean())
        selected = [r for r in rows if r["goal"] == goal]
        summary[goal]["paired_contrast_l2_error"] = float(np.mean([r["paired_contrast_l2_error"] for r in selected]))
        summary[goal]["paired_contrast_cosine"] = float(np.mean([r["paired_contrast_cosine"] for r in selected]))
    return rows, summary


def evaluate_matched_action_probe(model_name, checkpoint, head, contexts, branches, labels, records, out, require_cuda=True):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA required for matched action probe")
    adapter = load_adapter(model_name, checkpoint, head, HERE / "shared_config.json", device)
    sequences = np.zeros((17, adapter.cfg["planning_horizon"]), np.int64)
    sequences[:, 0] = np.arange(17)
    rows = []
    for pair_idx, record in enumerate(records):
        for condition, label in ((0, "valid"), (1, "invalid")):
            history = contexts[pair_idx, condition]
            pred = adapter.predict(history, [0, 0], sequences, num_samples=4, sample_seed=record["seed"])
            with torch.no_grad():
                logits = adapter.goal_head(pred.reshape(-1, pred.shape[-1]))
                prob = torch.sigmoid(logits).reshape(17, 4, adapter.cfg["planning_horizon"], 2)
                first = prob[:, :, 0].mean(dim=1).cpu().numpy()
                mean = prob.mean(dim=(1, 2)).cpu().numpy()
            goal_col = inventory_goal_index(record["goal"])
            real = np.asarray([adapter.score_observation(branches[pair_idx, condition, action, 0], goal_col)
                               for action in range(17)])
            for action in range(17):
                rows.append({"model": model_name, "seed": record["seed"], "pair_id": record["pair_id"],
                             "goal": record["goal"], "condition": label, "facing": record["facing"],
                             "action": action, "action_name": Action(action).name,
                             "simulator_success": bool(labels[pair_idx, condition, action, goal_col]),
                             "real_score": float(real[action]), "imagined_first_score": float(first[action, goal_col]),
                             "imagined_mean_score": float(mean[action, goal_col])})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {}
    for goal in CASES:
        summary[goal] = {}
        for condition in ("valid", "invalid"):
            selected = [r for r in rows if r["goal"] == goal and r["condition"] == condition]
            by_pair = {}
            for row in selected:
                by_pair.setdefault(row["pair_id"], []).append(row)
            pairs = list(by_pair.values())
            do_rows = [next(r for r in group if r["action"] == int(Action.DO.value)) for group in pairs]
            noop_rows = [next(r for r in group if r["action"] == int(Action.NOOP.value)) for group in pairs]
            summary[goal][condition] = {
                "states": len(pairs),
                "simulator_do_success_rate": float(np.mean([r["simulator_success"] for r in do_rows])),
                "real_do_strict_top1": float(np.mean([r["real_score"] > max(x["real_score"] for x in group if x["action"] != 5)
                                                       for group in pairs for r in [next(y for y in group if y["action"] == 5)]])),
                "predicted_first_do_strict_top1": float(np.mean([
                    next(r for r in group if r["action"] == 5)["imagined_first_score"] >
                    max(r["imagined_first_score"] for r in group if r["action"] != 5) for group in pairs])),
                "predicted_mean_do_strict_top1": float(np.mean([
                    next(r for r in group if r["action"] == 5)["imagined_mean_score"] >
                    max(r["imagined_mean_score"] for r in group if r["action"] != 5) for group in pairs])),
                "mean_real_do_minus_noop": float(np.mean([a["real_score"] - b["real_score"] for a, b in zip(do_rows, noop_rows)])),
                "mean_imagined_first_do_minus_noop": float(np.mean([
                    a["imagined_first_score"] - b["imagined_first_score"] for a, b in zip(do_rows, noop_rows)])),
                "mean_imagined_horizon_do_minus_noop": float(np.mean([
                    a["imagined_mean_score"] - b["imagined_mean_score"] for a, b in zip(do_rows, noop_rows)])),
            }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def evaluate_planners(checkpoints, heads, output, episodes=20, seed=82_001_000, probe_count=20):
    summary = {}
    for arm, pair in checkpoints.items():
        out = output / f"planner_{arm}"
        args = SimpleNamespace(episodes=episodes, planning_mode="equal_candidates",
            wallclock_budget_seconds=.1, eval_seed=seed, model_seed=4300,
            episode_limit=32, context=2, horizon=8, candidates=64, iterations=3,
            elite_fraction=.125, alpha=.25, samples=4, score_reduction="mean",
            oracle_min_success_rate=1.0, require_cuda=True,
            config=HERE / "shared_config.json", out=out, checkpoints=pair, heads=heads)
        evaluate(args)
        first_action = run_action_probe(pair, heads, output / f"first_action_{arm}",
                                        count=probe_count, require_cuda=True)
        summary[arm] = {"first_action": first_action}
    return summary


def _save_pair_data(out, split, data):
    contexts, branches, labels, records, report = data
    np.savez_compressed(out / f"{split}_matched_pairs.npz", contexts=contexts, branch_frames=branches,
                        inventory_increase=labels, records=np.asarray(json.dumps(records)),
                        report=np.asarray(json.dumps(report)))


def main():
    task = None
    if os.environ.get("CLEARML_TASK_ID"):
        from clearml import Task
        task = Task.init(project_name="Craftax JEPA", task_name="craftax-interaction-finetune",
                         reuse_last_task_id=True, auto_connect_frameworks=False)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lewm-checkpoint", required=True)
    parser.add_argument("--flow-jepa-checkpoint", required=True)
    parser.add_argument("--lewm-head", required=True)
    parser.add_argument("--flow-jepa-head", required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/interaction-finetune"))
    parser.add_argument("--train-pairs-per-goal", type=int, default=20)
    parser.add_argument("--eval-pairs-per-goal", type=int, default=20)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--pair-batch-size", type=int, default=2)
    parser.add_argument("--planner-episodes", type=int, default=20)
    parser.add_argument("--probe-count", type=int, default=20)
    args = parser.parse_args()

    import torch
    if torch.cuda.is_available() is False and os.environ.get("CLEARML_TASK_ID"):
        raise RuntimeError("interaction fine-tuning task requires CUDA")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps({"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.train_pairs_per_goal < 2:
        raise ValueError("train-pairs-per-goal must be at least 2 for paired gradient calibration")
    train_data = collect_matched_pairs(args.train_pairs_per_goal, 101_000_000)
    eval_data = collect_matched_pairs(args.eval_pairs_per_goal, 102_000_000)

    def all_frame_hashes(data):
        contexts, branches = data[0], data[1]
        return {hashlib.sha256(frame.tobytes()).digest() for frame in contexts.reshape(-1, 63, 63, 3)} | {
            hashlib.sha256(frame.tobytes()).digest() for frame in branches.reshape(-1, 63, 63, 3)}
    train_hashes, eval_hashes = all_frame_hashes(train_data), all_frame_hashes(eval_data)
    overlap = len(train_hashes & eval_hashes)
    if overlap:
        raise RuntimeError(f"matched train/eval RGB overlap: {overlap} frames")
    _save_pair_data(args.out, "train", train_data)
    _save_pair_data(args.out, "eval", eval_data)
    checkpoints = {"lewm": args.lewm_checkpoint, "flow_jepa": args.flow_jepa_checkpoint}
    heads = {"lewm": args.lewm_head, "flow_jepa": args.flow_jepa_head}
    initial, cfgs, encoded_train, encoded_eval = {}, {}, {}, {}
    for name in checkpoints:
        source = torch.load(local_copy(checkpoints[name]), map_location="cpu", weights_only=False)
        cfg = source["metadata"]["config"]
        model = build_model(name, cfg).to(device)
        model.load_state_dict(source["model"])
        c_train = encode_cached(model, train_data[0].reshape(-1, 2, 63, 63, 3), device).reshape(
            len(train_data[0]), 2, 2, cfg["latent_dim"])
        b_train_rgb = train_data[1].reshape(-1, 1, 63, 63, 3)
        t_train = encode_cached(model, b_train_rgb, device).reshape(
            len(train_data[0]), 2, 17, 8, cfg["latent_dim"])
        c_eval = encode_cached(model, eval_data[0].reshape(-1, 2, 63, 63, 3), device).reshape(
            len(eval_data[0]), 2, 2, cfg["latent_dim"])
        b_eval_rgb = eval_data[1].reshape(-1, 1, 63, 63, 3)
        t_eval = encode_cached(model, b_eval_rgb, device).reshape(
            len(eval_data[0]), 2, 17, 8, cfg["latent_dim"])
        initial[name], cfgs[name] = source["model"], cfg
        encoded_train[name], encoded_eval[name] = (c_train, t_train), (c_eval, t_eval)

    arm_checkpoints = {"native_only": {}, "interaction": {}}
    effect_summaries = {"baseline": {}, "native_only": {}, "interaction": {}}
    for name in checkpoints:
        eval_ctx, eval_target = encoded_eval[name]
        base_model = build_model(name, cfgs[name]).to(device)
        base_model.load_state_dict(initial[name]); base_model.eval()
        base_rows, effect_summaries["baseline"][name] = _effect_rows(
            base_model, name, eval_ctx, eval_target, eval_data[3], "baseline", 5511)
        base_dir = args.out / "baseline" / name
        base_dir.mkdir(parents=True, exist_ok=True)
        with (base_dir / "heldout_matched_effects.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(base_rows[0])); writer.writeheader(); writer.writerows(base_rows)
        (base_dir / "heldout_matched_effects.json").write_text(json.dumps(effect_summaries["baseline"][name], indent=2) + "\n")
        train_ctx, train_target = encoded_train[name]
        for use_interaction, arm in ((False, "native_only"), (True, "interaction")):
            fine, weight, _ = fit_pair_arm(name, initial[name], cfgs[name], train_ctx, train_target,
                train_data[3], args.out / arm / name, use_interaction=use_interaction,
                steps=args.steps, pair_batch_size=args.pair_batch_size, seed=4411)
            arm_checkpoints[arm][name] = str(args.out / arm / name / f"{name}.pt")
            effect_rows, effect_summaries[arm][name] = _effect_rows(
                fine, name, eval_ctx, eval_target, eval_data[3], arm, 5511)
            effect_dir = args.out / arm / name
            with (effect_dir / "heldout_matched_effects.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(effect_rows[0])); writer.writeheader(); writer.writerows(effect_rows)
            (effect_dir / "heldout_matched_effects.json").write_text(json.dumps(effect_summaries[arm][name], indent=2) + "\n")

    matched_probe_summary = {}
    for arm, pair in arm_checkpoints.items():
        matched_probe_summary[arm] = {}
        for name in pair:
            matched_probe_summary[arm][name] = evaluate_matched_action_probe(
                name, pair[name], heads[name], eval_data[0], eval_data[1], eval_data[2], eval_data[3],
                args.out / f"matched_action_probe_{arm}_{name}", require_cuda=True)

    planner = evaluate_planners(arm_checkpoints, heads, args.out,
                                episodes=args.planner_episodes, probe_count=args.probe_count)
    result = {"train_pairs_per_goal": args.train_pairs_per_goal,
              "eval_pairs_per_goal": args.eval_pairs_per_goal,
              "train_report": train_data[4], "eval_report": eval_data[4],
              "exact_rgb_overlap": overlap, "train_rgb_unique": len(train_hashes),
              "eval_rgb_unique": len(eval_hashes), "steps_per_model_arm": args.steps,
              "pair_batch_size": args.pair_batch_size,
              "interaction_definition": "real/predicted DO−NOOP effect matching on valid and invalid twins plus matched valid−invalid effect contrast",
              "flow_inference": "shared source noise across DO, NOOP, and twin conditions; full configured 8-step Euler integration differentiated",
              "fixed_heads": heads, "effect_summaries": effect_summaries,
              "matched_all_action_probe": matched_probe_summary,
              "planner_evaluations": planner,
              "historical_baseline": {"task_id": "37125a49397d49d3baaf9440dc1c9cd3",
                  "wood": {"lewm": "5/20", "flow_jepa": "10/20"},
                  "stone": {"lewm": "2/20", "flow_jepa": "2/20"}}}
    (args.out / "interaction_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if task:
        for path in args.out.rglob("*"):
            if path.is_file():
                key = str(path.relative_to(args.out)).replace("/", "__")
                task.upload_artifact(key, artifact_object=str(path), wait_on_upload=True)
        task.close()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
