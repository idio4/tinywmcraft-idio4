"""Matched counterfactual and action-delta fine-tuning for LeWM and Flow-JEPA."""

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
from mechanics_eval.scenarios import Engine, catalog, u8
from planning_eval import evaluate
from train_model import build_model
from first_action_probe import randomize_background


CASES = (("wood", "gather_wood"), ("wood", "gather_empty"),
         ("stone", "gather_stone"), ("stone", "gather_stone_no_tool"))


def collect_counterfactuals(per_case: int, seed_base: int, horizon: int = 8):
    """Gather 17 matched action branches, each followed by NOOPs, from fresh states."""
    import jax

    engine, specs = Engine(), {s.name: s for s in catalog()}
    count = per_case * len(CASES)
    contexts = np.empty((count, 2, 63, 63, 3), np.uint8)
    branches = np.empty((count, 17, horizon, 63, 63, 3), np.uint8)
    labels = np.zeros((count, 17, 2), np.float32)
    records = []
    episode = 0
    offsets = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}
    for case_index, (goal, name) in enumerate(CASES):
        spec = specs[name]
        for i in range(per_case):
            seed = seed_base + case_index * per_case + i
            direction = 1 + ((case_index * per_case + i) % 4)
            state = randomize_background(engine.construct(spec, seed, context=2), seed)
            center = np.asarray([32, 32], np.int32)
            dr, dc = offsets[direction]
            target_pos = (int(center[0] + dr), int(center[1] + dc))
            grid = state.map.at[32, 33].set(B.GRASS.value)
            block = (B.TREE.value if name == "gather_wood" else
                     B.STONE.value if name in ("gather_stone", "gather_stone_no_tool") else B.GRASS.value)
            grid = grid.at[target_pos[0], target_pos[1]].set(block)
            state = state.replace(map=grid, player_direction=direction)
            contexts[episode, 0] = u8(engine.render(state))
            root_key = jax.random.PRNGKey(seed + 500_000)
            _, base, _, _, _ = engine.step(jax.random.fold_in(root_key, 0), state, Action.NOOP.value)
            contexts[episode, 1] = u8(engine.render(base))
            before = {item: int(getattr(base.inventory, item)) for item in ("wood", "stone")}
            for action in range(17):
                branch_state = base
                for step in range(horizon):
                    current_action = int(action) if step == 0 else Action.NOOP.value
                    key = jax.random.fold_in(root_key, step + 1)
                    _, branch_state, _, _, _ = engine.step(key, branch_state, current_action)
                    branches[episode, action, step] = u8(engine.render(branch_state))
                    if step == 0:
                        for col, item in enumerate(("wood", "stone")):
                            labels[episode, action, col] = float(int(getattr(branch_state.inventory, item)) > before[item])
            records.append({"episode": episode, "goal": goal, "scenario": name, "seed": seed,
                            "facing": direction, "expected_do_success": name in ("gather_wood", "gather_stone")})
            episode += 1
            interval = max(1, per_case // 4)
            if i == 0 or (i + 1) % interval == 0 or i + 1 == per_case:
                print(json.dumps({"phase": "counterfactual_collection", "scenario": name,
                                  "completed": i + 1, "total": per_case,
                                  "branches": episode * 17}), flush=True)
    train_hashes = {hashlib.sha256(frame.tobytes()).digest() for frame in contexts.reshape(-1, 63, 63, 3)}
    branch_hashes = {hashlib.sha256(frame.tobytes()).digest() for frame in branches.reshape(-1, 63, 63, 3)}
    report = {"contexts": count, "branch_frames": int(count * 17 * horizon),
              "unique_context_rgb": len(train_hashes), "unique_branch_rgb": len(branch_hashes),
              "do_successes": {f"{goal}/{name}": int(labels[i * per_case:(i + 1) * per_case, 5,
                                                                      0 if goal == "wood" else 1].sum())
                               for i, (goal, name) in enumerate(CASES)},
              "episode_seed_range": [seed_base, seed_base + count - 1]}
    return contexts, branches, labels, records, report


def encode_cached(model, rgb, device, chunk=128):
    import torch

    rows = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rgb), chunk):
            pixels = torch.as_tensor(rgb[start:start + chunk].copy(), device=device).permute(0, 1, 4, 2, 3)
            emb = model.encode({"pixels": pixels})["emb"]
            if emb.ndim == 4:
                emb = emb.squeeze(2)
            rows.append(emb.cpu())
    return torch.cat(rows).to(device)


def trainable_params(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in (model.action_encoder, model.predictor, model.pred_proj):
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def losses_for_batch(model, model_name, ctx, target, actions, step_seed, return_deltas=False):
    import torch
    import torch.nn.functional as F

    batch, action_count, horizon, dim = target.shape
    context = ctx[:, None].expand(-1, action_count, -1, -1).reshape(batch * action_count, ctx.shape[1], dim)
    action_ids = torch.as_tensor(actions, device=ctx.device).expand(batch, -1, -1)
    if model_name == "lewm":
        aligned = torch.cat((torch.zeros_like(action_ids[:, :, :1]), action_ids[:, :, :1]), dim=2)
        onehot = F.one_hot(aligned, 17).float().reshape(batch * action_count, 2, 17)
        action_emb = model.action_encoder(onehot)
        prediction = model.predict(context, action_emb).reshape(batch, action_count, 2, dim)
        target_short = torch.stack((ctx[:, 1, None, :].expand(-1, action_count, -1), target[:, :, 0]), dim=2)
        native = F.mse_loss(prediction, target_short)
        predicted_delta = prediction[:, :, 1] - prediction[:, 0:1, 1]
        true_delta = target[:, :, 0] - target[:, 0:1, 0]
        auxiliary = F.mse_loss(predicted_delta, true_delta)
        return (native, auxiliary, predicted_delta, true_delta) if return_deltas else (native, auxiliary)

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
    native = F.mse_loss(pred_velocity, target_velocity)

    # Auxiliary prediction starts at t=0, where the model sees the same sampled
    # source noise for every action branch and no clean target information.
    aux_generator = torch.Generator(device=ctx.device).manual_seed(step_seed + 1_000_003)
    base_source = torch.randn((batch, horizon, 1, dim), device=ctx.device,
                              dtype=target.dtype, generator=aux_generator)
    source = base_source[:, None].expand(-1, action_count, -1, -1, -1).reshape(
        batch * action_count, horizon, 1, dim
    )
    t0 = torch.zeros(batch * action_count, device=ctx.device)
    velocity0 = model.predictor(source, history, act_emb, t0)
    velocity0 = model._apply_token_module(model.pred_proj, velocity0)
    x0 = source + velocity0
    first = x0[:, 0, 0].reshape(batch, action_count, dim)
    predicted_delta = first - first[:, 0:1]
    true_delta = target[:, :, 0] - target[:, 0:1, 0]
    auxiliary = F.mse_loss(predicted_delta, true_delta)
    return (native, auxiliary, predicted_delta, true_delta) if return_deltas else (native, auxiliary)


def grad_norm(loss, params, retain_graph=False):
    import torch
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    return torch.sqrt(sum((g.detach().square().sum() for g in grads if g is not None),
                         torch.zeros((), device=loss.device)))


def fit_arm(model_name, initial, model_cfg, ctx, target, labels, out, *, use_aux,
            steps, batch_size, seed, lr=5e-5):
    import torch

    torch.manual_seed(seed)
    model = build_model(model_name, model_cfg).to(ctx.device)
    model.load_state_dict(initial)
    model.eval()  # disables dropout so the matched arms see identical native randomness
    params = trainable_params(model)
    action_ids = torch.arange(17, device=ctx.device).view(1, 17, 1).expand(len(ctx), -1, -1)
    per_case = len(ctx) // 4
    rep_ids = torch.as_tensor([case * per_case + per_case // 2 for case in range(4)], device=ctx.device)
    native0, aux0 = losses_for_batch(model, model_name, ctx[rep_ids], target[rep_ids],
                                     action_ids[rep_ids], seed)
    native_norm = grad_norm(native0, params, retain_graph=True)
    aux_norm = grad_norm(aux0, params)
    aux_weight = float((.25 * native_norm / aux_norm.clamp(min=1e-12)).clamp(0.1, 100_000).item())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    rng = torch.Generator(device=ctx.device).manual_seed(seed + 2000)
    logs = []
    scaled_ratio = float(aux_weight * aux_norm / native_norm.clamp(min=1e-12)) if use_aux else 0.0
    for step in range(steps):
        ids = torch.randint(len(ctx), (batch_size,), device=ctx.device, generator=rng)
        native, auxiliary = losses_for_batch(model, model_name, ctx[ids], target[ids], action_ids[ids], seed + step * 31)
        loss = native + aux_weight * auxiliary if use_aux else native
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            logs.append({"step": step + 1, "native_loss": float(native.detach()),
                         "auxiliary_delta_loss": float(auxiliary.detach()),
                         "combined_loss": float(loss.detach()), "aux_weight": aux_weight,
                         "initial_native_grad_norm": float(native_norm),
                         "initial_aux_grad_norm": float(aux_norm),
                         "scaled_aux_to_native_grad_ratio": scaled_ratio})
            print(json.dumps({"phase": "counterfactual_finetune", "model": model_name,
                              "arm": "auxiliary" if use_aux else "counterfactual_only",
                              **logs[-1]}), flush=True)
    checkpoint = {"model": model.state_dict(), "metadata": {"model": model_name,
                  "config": model_cfg, "counterfactual_variant": "auxiliary" if use_aux else "counterfactual_only",
                  "updates": steps, "aux_weight": aux_weight, "encoder_projector_frozen": True}}
    out.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out / f"{model_name}.pt")
    (out / "training_metrics.json").write_text(json.dumps(logs, indent=2) + "\n")
    return model, aux_weight, logs


def save_dataset(out, split, contexts, branches, labels, records, report):
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{split}_counterfactuals.npz"
    np.savez_compressed(path, contexts=contexts, branch_frames=branches,
                        inventory_increase=labels, records=np.asarray(json.dumps(records)),
                        report=np.asarray(json.dumps(report)))
    return path


def evaluate_delta_rows(model, model_name, ctx, target, labels, records, arm, seed):
    import torch
    import torch.nn.functional as F

    rows = []
    actions = torch.arange(17, device=ctx.device).view(1, 17, 1)
    native_values, auxiliary_values = [], []
    with torch.no_grad():
        for start in range(0, len(ctx), 4):
            end = min(start + 4, len(ctx))
            native, auxiliary, pred, actual = losses_for_batch(
                model, model_name, ctx[start:end], target[start:end],
                actions.expand(end - start, -1, -1), seed + start, return_deltas=True)
            native_values.append(float(native)); auxiliary_values.append(float(auxiliary))
            pnorm = torch.linalg.vector_norm(pred, dim=-1)
            anorm = torch.linalg.vector_norm(actual, dim=-1)
            err = torch.linalg.vector_norm(pred - actual, dim=-1)
            cosine = F.cosine_similarity(pred, actual, dim=-1)
            for b in range(end - start):
                rec = records[start + b]
                for action in range(17):
                    rows.append({"model": model_name, "arm": arm, "goal": rec["goal"],
                                 "scenario": rec["scenario"], "seed": rec["seed"],
                                 "facing": rec["facing"], "action": action,
                                 "simulator_success": bool(labels[start + b, action, 0 if rec["goal"] == "wood" else 1]),
                                 "predicted_delta_l2": float(pnorm[b, action]),
                                 "actual_delta_l2": float(anorm[b, action]),
                                 "delta_l2_error": float(err[b, action]),
                                 "delta_cosine": float(cosine[b, action])})
    selected = [r for r in rows if r["action"] == 5]
    result = {"heldout_native_loss": float(np.mean(native_values)),
              "heldout_aux_delta_loss": float(np.mean(auxiliary_values)),
              "do_success_delta_l2_error": float(np.mean([r["delta_l2_error"] for r in selected if r["simulator_success"]])),
              "failed_do_delta_l2_error": float(np.mean([r["delta_l2_error"] for r in selected if not r["simulator_success"]])),
              "successful_do_delta_cosine": float(np.mean([r["delta_cosine"] for r in selected if r["simulator_success"]])),
              "rows": len(rows)}
    return rows, result


def evaluate_planners(checkpoints, heads, output, episodes=20, seed=82_001_000, state_count=20):
    from first_action_probe import run as action_probe
    from repair_experiment import paired_latent_diagnostics

    summary = {}
    arms = {
        "baseline": checkpoints,
        "counterfactual_only": {model: str(output / "counterfactual_only" / model / f"{model}.pt") for model in checkpoints},
        "auxiliary": {model: str(output / "auxiliary" / model / f"{model}.pt") for model in checkpoints},
    }
    for arm, pair in arms.items():
        out = output / f"planner_{arm}"
        args = SimpleNamespace(episodes=episodes, planning_mode="equal_candidates",
            wallclock_budget_seconds=.1, eval_seed=seed, model_seed=4300,
            episode_limit=32, context=2, horizon=8, candidates=64, iterations=3,
            elite_fraction=.125, alpha=.25, samples=4, score_reduction="mean",
            oracle_min_success_rate=1.0, require_cuda=True,
            config=HERE / "shared_config.json", out=out, checkpoints=pair, heads=heads)
        evaluate(args)
        if arm != "baseline":
            action_probe(pair, heads, output / f"first_action_{arm}", count=state_count, require_cuda=True)
            summary[arm] = paired_latent_diagnostics(pair, heads, HERE / "shared_config.json",
                                                     output / f"latent_{arm}", True, state_count)
    return summary


def main():
    task = None
    if os.environ.get("CLEARML_TASK_ID"):
        from clearml import Task
        task = Task.init(project_name="Craftax JEPA", task_name="craftax-counterfactual-finetune",
                         reuse_last_task_id=True, auto_connect_frameworks=False)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lewm-checkpoint", required=True)
    parser.add_argument("--flow-jepa-checkpoint", required=True)
    parser.add_argument("--lewm-head", required=True)
    parser.add_argument("--flow-jepa-head", required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/counterfactual-finetune"))
    parser.add_argument("--train-per-case", type=int, default=20)
    parser.add_argument("--eval-per-case", type=int, default=20)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--planner-episodes", type=int, default=20)
    parser.add_argument("--diagnostic-states", type=int, default=20)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()
    import torch
    if torch.cuda.is_available() is False and os.environ.get("CLEARML_TASK_ID"):
        raise RuntimeError("counterfactual finetuning task requires CUDA")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps({"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    train_data = collect_counterfactuals(args.train_per_case, 98_000_000)
    eval_data = collect_counterfactuals(args.eval_per_case, 99_000_000)
    def frame_hashes(data):
        contexts, branches = data[0], data[1]
        return {hashlib.sha256(frame.tobytes()).digest() for frame in contexts.reshape(-1, 63, 63, 3)} | {
            hashlib.sha256(frame.tobytes()).digest() for frame in branches.reshape(-1, 63, 63, 3)}
    overlap = len(frame_hashes(train_data) & frame_hashes(eval_data))
    if overlap:
        raise RuntimeError(f"train/eval counterfactual RGB overlap: {overlap} frames")
    split_rgb_overlap = {"exact_rgb_frame_overlap": overlap,
                         "train_unique_rgb_frames": len(frame_hashes(train_data)),
                         "eval_unique_rgb_frames": len(frame_hashes(eval_data))}
    save_dataset(args.out, "train", *train_data)
    save_dataset(args.out, "eval", *eval_data)
    checkpoints = {"lewm": args.lewm_checkpoint, "flow_jepa": args.flow_jepa_checkpoint}
    heads = {"lewm": args.lewm_head, "flow_jepa": args.flow_jepa_head}
    models, cfgs, encoded, eval_encoded = {}, {}, {}, {}
    from goal_heads import local_copy
    for name in checkpoints:
        state = torch.load(local_copy(checkpoints[name]), map_location="cpu", weights_only=False)
        cfg = state["metadata"]["config"]
        model = build_model(name, cfg).to(device)
        model.load_state_dict(state["model"])
        contexts = encode_cached(model, train_data[0], device)
        branches_rgb = train_data[1].reshape(-1, 1, 63, 63, 3)
        targets = encode_cached(model, branches_rgb, device).reshape(
            len(train_data[0]), 17, 8, cfg["latent_dim"]
        )
        eval_contexts = encode_cached(model, eval_data[0], device)
        eval_branches_rgb = eval_data[1].reshape(-1, 1, 63, 63, 3)
        eval_targets = encode_cached(model, eval_branches_rgb, device).reshape(
            len(eval_data[0]), 17, 8, cfg["latent_dim"]
        )
        models[name], cfgs[name], encoded[name] = state["model"], cfg, (contexts, targets)
        eval_encoded[name] = (eval_contexts, eval_targets)

    for name in checkpoints:
        ctx, target = encoded[name]
        eval_ctx, eval_target = eval_encoded[name]
        baseline_model = build_model(name, cfgs[name]).to(device)
        baseline_model.load_state_dict(models[name]); baseline_model.eval()
        base_rows, base_metrics = evaluate_delta_rows(
            baseline_model, name, eval_ctx, eval_target, eval_data[2], eval_data[3], "baseline", 5511)
        base_dir = args.out / "baseline" / name
        base_dir.mkdir(parents=True, exist_ok=True)
        with (base_dir / "heldout_action_delta.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(base_rows[0])); writer.writeheader(); writer.writerows(base_rows)
        (base_dir / "heldout_action_delta.json").write_text(json.dumps(base_metrics, indent=2) + "\n")
        for use_aux, arm_name in ((False, "counterfactual_only"), (True, "auxiliary")):
            fine_model, aux_weight, logs = fit_arm(name, models[name], cfgs[name], ctx, target, train_data[2],
                args.out / arm_name / name, use_aux=use_aux, steps=args.steps,
                batch_size=args.batch_size, seed=4411)
            if not args.skip_eval:
                eval_ctx, eval_target = eval_encoded[name]
                delta_rows, delta_metrics = evaluate_delta_rows(
                    fine_model, name, eval_ctx, eval_target, eval_data[2], eval_data[3], arm_name, 5511)
                arm_dir = args.out / arm_name / name
                with (arm_dir / "heldout_action_delta.csv").open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(delta_rows[0])); writer.writeheader(); writer.writerows(delta_rows)
                (arm_dir / "heldout_action_delta.json").write_text(json.dumps(delta_metrics, indent=2) + "\n")
    planner = {} if args.skip_eval else evaluate_planners(checkpoints, heads, args.out,
                                                          args.planner_episodes, state_count=args.diagnostic_states)
    result = {"train_contexts": len(train_data[0]), "eval_contexts": len(eval_data[0]),
              "train_data_report": train_data[4], "eval_data_report": eval_data[4],
              "split_rgb_overlap": split_rgb_overlap,
              "train_per_case": args.train_per_case, "eval_per_case": args.eval_per_case,
              "steps_per_model_arm": args.steps, "batch_size_contexts": args.batch_size,
              "frozen_heads": heads, "planner_evaluations": planner,
              "note": "native predictor objective in both arms; auxiliary arm adds gradient-scaled first-step simulator delta loss"}
    (args.out / "counterfactual_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if task:
        for path in args.out.rglob("*"):
            if path.is_file():
                key = str(path.relative_to(args.out)).replace("/", "__")
                task.upload_artifact(key, artifact_object=str(path), wait_on_upload=True)
        task.close()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
