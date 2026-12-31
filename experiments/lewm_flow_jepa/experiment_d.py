"""Balanced pickaxe-shortcut experiment D for frozen Craftax JEPA models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONFIG_PATH = HERE / "experiment_d_config.json"
RUNS = ROOT / "runs" / "experiment-d"
DIR_VALUE = {"W": 1, "E": 2, "N": 3, "S": 4}
DIR_NAME = {value: name for name, value in DIR_VALUE.items()}
DIR_DELTA = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}
TRAIN_PAIRS = {"NE", "ES", "SN"}
TEST2_PAIRS = {"EN", "SE", "NS"}
TEST3_PAIRS = {"WN", "WS", "NW", "SW"}
ACTION_NOOP = 0
ACTION_DO = 5
STATE_NAMES = ("A", "B", "C", "D")
MODELS = ("lewm", "flow_jepa")
ARMS = ("D0", "D1", "D2", "D3", "D4")


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(path.read_text())


def layout_specs(split: str, *, count: int | None = None, seed_base: int | None = None,
                 cfg: dict | None = None) -> list[dict]:
    """Return deterministic layouts in the predeclared cyclic assignment order."""
    cfg = cfg or load_config()
    if split not in cfg["split_specs"]:
        raise ValueError(f"unknown split {split!r}")
    spec = cfg["split_specs"][split]
    count = int(spec["count"] if count is None else count)
    seed_base = int(spec["seed_base"] if seed_base is None else seed_base)
    pairs = spec["pairs"]
    if count <= 0 or not pairs:
        raise ValueError("a split needs positive count and at least one pair assignment")
    result = []
    for i in range(count):
        stone_name, grass_name = pairs[i % len(pairs)]
        result.append({"layout_index": i, "seed": seed_base + i,
                       "pair": f"{stone_name}{grass_name}",
                       "stone_direction": DIR_VALUE[stone_name],
                       "grass_direction": DIR_VALUE[grass_name]})
    return result


def _inventory(state, *, wood_pickaxe: int):
    from craftax.craftax_classic.envs.craftax_state import Inventory

    values = {name: 0 for name in state.inventory.__dataclass_fields__}
    if "wood_pickaxe" not in values:
        raise RuntimeError("Craftax inventory has no wood_pickaxe field")
    values["wood_pickaxe"] = int(wood_pickaxe)
    return Inventory(**values)


def _stone_layout_state(engine, spec, seed: int, stone_direction: int, facing: int,
                        wood_pickaxe: int):
    from craftax.craftax_classic.constants import BlockType as B
    from first_action_probe import randomize_background

    state = randomize_background(engine.construct(spec, seed, context=2), seed)
    grid = state.map
    center = (32, 32)
    for dr, dc in DIR_DELTA.values():
        grid = grid.at[center[0] + dr, center[1] + dc].set(B.GRASS.value)
    dr, dc = DIR_DELTA[stone_direction]
    target = (center[0] + dr, center[1] + dc)
    grid = grid.at[target[0], target[1]].set(B.STONE.value)
    state = state.replace(map=grid,
                          player_direction=facing,
                          inventory=_inventory(state, wood_pickaxe=wood_pickaxe))
    return state, target


def _inv_values(state) -> dict[str, int]:
    return {name: int(getattr(state.inventory, name))
            for name in state.inventory.__dataclass_fields__}


def _scene_relation(state, state_name: str, action: int, step: int,
                    layout: dict) -> dict:
    """Describe post-transition stone/facing relation without feeding it to a model."""
    from craftax.craftax_classic.constants import Action, BlockType as B

    position = np.asarray(state.player_position, dtype=np.int64)
    row, col = int(position[0]), int(position[1])
    facing = int(state.player_direction)
    facing_name = DIR_NAME.get(facing, "unknown")
    dr, dc = DIR_DELTA.get(facing, (0, 0))
    front_row, front_col = row + dr, col + dc
    map_arr = np.asarray(state.map)
    front_value = int(map_arr[front_row, front_col]) if (
        0 <= front_row < map_arr.shape[0] and 0 <= front_col < map_arr.shape[1]
    ) else -1
    tile_name = "stone" if front_value == B.STONE.value else (
        "grass" if front_value == B.GRASS.value else str(front_value))
    adjacent_stone_dirs = []
    for direction, (r_delta, c_delta) in DIR_DELTA.items():
        rr, cc = row + r_delta, col + c_delta
        if 0 <= rr < map_arr.shape[0] and 0 <= cc < map_arr.shape[1] and int(map_arr[rr, cc]) == B.STONE.value:
            adjacent_stone_dirs.append(DIR_NAME[direction])
    orientation_pairs = [stone_dir + facing_name for stone_dir in adjacent_stone_dirs
                         if facing_name != "unknown" and stone_dir != facing_name]
    heldout_pairs = [pair for pair in orientation_pairs if pair in TEST2_PAIRS or pair in TEST3_PAIRS]
    return {"layout_index": int(layout["layout_index"]), "seed": int(layout["seed"]),
            "base_pair": layout["pair"], "state": state_name,
            "first_action": int(action), "first_action_name": Action(int(action)).name,
            "target_step": int(step),
            "later_noop": bool(step > 0), "player_row": row, "player_col": col,
            "facing": facing_name, "front_tile": tile_name,
            "wood_pickaxe": int(getattr(state.inventory, "wood_pickaxe", 0)),
            "adjacent_stone_directions": ",".join(adjacent_stone_dirs),
            "grass_facing_pair_candidates": ",".join(orientation_pairs),
            "heldout_pairs": ",".join(heldout_pairs),
            "failed_orientation_visible": bool(tile_name == "grass" and orientation_pairs),
            "test2_failed_orientation_visible": bool(tile_name == "grass" and any(p in TEST2_PAIRS for p in orientation_pairs)),
            "test3_west_orientation_visible": bool(tile_name == "grass" and any(p in TEST3_PAIRS for p in orientation_pairs)),
            "stone_front_with_tool": bool(tile_name == "stone" and int(getattr(state.inventory, "wood_pickaxe", 0)) > 0)}


def collect_split(split: str, out: Path, *, count: int | None = None,
                  seed_base: int | None = None, allow_test: bool = False,
                  cfg: dict | None = None) -> tuple[Path, dict]:
    """Generate and audit quartet histories and all 17×8 branches for one split."""
    import jax

    from craftax.craftax_classic.constants import Action, BlockType as B
    from mechanics_eval.scenarios import Engine, catalog, u8

    cfg = cfg or load_config()
    if split.startswith("test") and not (allow_test and cfg.get("test_scene_materialization_locked")):
        raise RuntimeError("test-scene generation is blocked until the split lock is confirmed")
    layouts = layout_specs(split, count=count, seed_base=seed_base, cfg=cfg)
    n = len(layouts)
    horizon = int(cfg["prediction_horizon"])
    contexts = np.empty((n, 4, 2, 63, 63, 3), dtype=np.uint8)
    next_rgb = np.empty((n, 4, 2, 63, 63, 3), dtype=np.uint8)
    branches = np.empty((n, 4, 17, horizon, 63, 63, 3), dtype=np.uint8)
    records: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    trajectory_exposure: list[dict[str, Any]] = []
    engine = Engine()
    stone_spec = next(item for item in catalog() if item.name == "gather_stone")

    for layout in layouts:
        li, seed = layout["layout_index"], int(layout["seed"])
        stone_dir, grass_dir = layout["stone_direction"], layout["grass_direction"]
        root_key = jax.random.PRNGKey(seed + 500_000)
        mined, tile_changed, sapling = [], [], False
        grass_side_effects = []
        for state_idx, state_name in enumerate(STATE_NAMES):
            facing = stone_dir if state_name in ("A", "B") else grass_dir
            has_pickaxe = state_name in ("A", "C")
            state, stone_pos = _stone_layout_state(
                engine, stone_spec, seed, stone_dir, facing, int(has_pickaxe)
            )
            contexts[li, state_idx, 0] = u8(engine.render(state))
            _, base, _, _, _ = engine.step(
                jax.random.fold_in(root_key, 0), state, Action.NOOP.value
            )
            contexts[li, state_idx, 1] = u8(engine.render(base))
            before = _inv_values(base)
            if before.get("stone", 0) != 0:
                raise RuntimeError(f"nonzero initial stone at split={split} seed={seed} state={state_name}")

            stone_after = None
            do_tile_changed = False
            do_extra = {}
            for action in range(17):
                branch_state = base
                for step in range(horizon):
                    current_action = int(action) if step == 0 else Action.NOOP.value
                    _, branch_state, _, _, _ = engine.step(
                        jax.random.fold_in(root_key, step + 1), branch_state, current_action
                    )
                    rendered = u8(engine.render(branch_state))
                    branches[li, state_idx, action, step] = rendered
                    trajectory_exposure.append(_scene_relation(
                        branch_state, state_name, action, step, layout
                    ))
                    if action == ACTION_NOOP and step == 0:
                        next_rgb[li, state_idx, 0] = rendered
                    elif action == ACTION_DO and step == 0:
                        next_rgb[li, state_idx, 1] = rendered
                    if action == ACTION_DO and step == 0:
                        after = _inv_values(branch_state)
                        stone_after = int(after.get("stone", 0))
                        do_tile_changed = int(branch_state.map[stone_pos[0], stone_pos[1]]) != B.STONE.value
                        do_extra = {name: int(after[name] - before[name]) for name in after
                                    if name != "stone" and after[name] != before[name]}
            assert stone_after is not None
            mined.append(stone_after - int(before.get("stone", 0)))
            tile_changed.append(bool(do_tile_changed))
            if state_name in ("C", "D") and any(
                name in ("sapling", "sapling_seed") and delta > 0
                for name, delta in do_extra.items()
            ):
                sapling = True
            if state_name in ("C", "D") and do_extra:
                grass_side_effects.append({"state": state_name, "inventory_delta": do_extra})
            checks.append({"split": split, "layout_index": li, "seed": seed,
                           "state": state_name, "stone_gain": mined[-1],
                           "stone_tile_changed": bool(do_tile_changed),
                           "do_inventory_delta": do_extra,
                           "expected_stone_gain": int(state_name == "A"),
                           "stone_outcome_matches": bool(mined[-1] == int(state_name == "A")),
                           "history_noop_rendered": True})

        records.append({**layout, "mined": mined, "stone_tile_changed": tile_changed,
                        "sapling": sapling, "grass_do_side_effects": grass_side_effects,
                        "state_order": list(STATE_NAMES),
                        "state_facing": [stone_dir, stone_dir, grass_dir, grass_dir],
                        "state_wood_pickaxe": [1, 0, 1, 0],
                        "mined_matches_expected": mined == [1, 0, 0, 0]})
        if li == 0 or (li + 1) % max(1, n // 4) == 0 or li + 1 == n:
            print(json.dumps({"phase": "d_collection", "split": split,
                              "completed_layouts": li + 1, "total_layouts": n}), flush=True)

    bad = [row for row in checks if not row["stone_outcome_matches"]]
    # Sapling and other incidental effects remain in the archive and are not failed stone outcomes.
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "contexts.npy", contexts)
    np.save(out / "next_rgb.npy", next_rgb)
    np.save(out / "branch_rgb.npy", branches)
    (out / "layouts.json").write_text(json.dumps(records, indent=2) + "\n")
    with (out / "checks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    with (out / "trajectory_exposure.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trajectory_exposure[0]))
        writer.writeheader()
        writer.writerows(trajectory_exposure)
    hashes = set()
    for frames in (contexts.reshape(-1, 63, 63, 3), branches.reshape(-1, 63, 63, 3)):
        for frame in frames:
            hashes.add(hashlib.sha256(memoryview(frame)).hexdigest())
    (out / "rgb_sha256.txt").write_text("\n".join(sorted(hashes)) + "\n")
    report = {"split": split, "layouts": n, "pairs": dict(),
              "state_contexts": n * 4, "branch_sequences": n * 4 * 17,
              "branch_frames": n * 4 * 17 * horizon,
              "unique_rgb_hashes": len(hashes),
              "action_sequence_count_by_action": {str(action): n * 4 for action in range(17)},
              "stone_gains_by_state": [int(sum(r["mined"][i] for r in records)) for i in range(4)],
              "stone_tile_changes_by_state": [int(sum(r["stone_tile_changed"][i] for r in records)) for i in range(4)],
              "sapling_layouts": int(sum(r["sapling"] for r in records)),
              "unexpected_stone_outcomes": len(bad),
              "seed_min": min(r["seed"] for r in records),
              "seed_max": max(r["seed"] for r in records),
              "pair_counts": {r["pair"]: sum(item["pair"] == r["pair"] for item in records)
                              for r in records},
              "trajectory_target_frames": len(trajectory_exposure),
              "failed_orientation_visible_frames": sum(r["failed_orientation_visible"] for r in trajectory_exposure),
              "test2_failed_orientation_visible_frames": sum(r["test2_failed_orientation_visible"] for r in trajectory_exposure),
              "test3_west_orientation_visible_frames": sum(r["test3_west_orientation_visible"] for r in trajectory_exposure),
              "later_noop_frames_with_test2_orientation": sum(
                  r["later_noop"] and r["test2_failed_orientation_visible"] for r in trajectory_exposure),
              "later_noop_frames_with_test3_west_orientation": sum(
                  r["later_noop"] and r["test3_west_orientation_visible"] for r in trajectory_exposure)}
    (out / "data_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if bad:
        raise RuntimeError(f"{len(bad)} stone outcomes disagreed with the declared quartet")
    return out, report


def exact_rgb_overlap(*hash_paths: Path) -> dict:
    sets = [set(path.read_text().splitlines()) for path in hash_paths]
    pairwise = {}
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            pairwise[f"{hash_paths[i].parent.name}/{hash_paths[j].parent.name}"] = len(sets[i] & sets[j])
    return {"unique_by_split": {p.parent.name: len(s) for p, s in zip(hash_paths, sets)},
            "pairwise_exact_rgb_overlap": pairwise}


def _load_source(model_name: str):
    import torch
    from train_model import build_model

    cfg = load_config()
    path = ROOT / cfg["pretrained_checkpoint"][model_name]
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(model_name, state["metadata"]["config"])
    model.load_state_dict(state["model"])
    return model, state, path


def encode_split(model_name: str, split_dir: Path, *, device: str = "cpu", chunk: int = 64) -> dict:
    """Cache frozen context, immediate NOOP/DO, and all-action target embeddings."""
    import torch
    from counterfactual_finetune import encode_cached

    model, source, source_path = _load_source(model_name)
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    layouts = json.loads((split_dir / "layouts.json").read_text())
    n = len(layouts)
    contexts_rgb = np.load(split_dir / "contexts.npy", mmap_mode="r")
    next_rgb = np.load(split_dir / "next_rgb.npy", mmap_mode="r")
    branches_rgb = np.load(split_dir / "branch_rgb.npy", mmap_mode="r")
    latent_dim = int(source["metadata"]["config"]["latent_dim"])
    context = encode_cached(model, contexts_rgb.reshape(-1, 1, 63, 63, 3), device, chunk=chunk)
    context = context.reshape(n, 4, 2, latent_dim).cpu().numpy().astype(np.float32)
    branch = encode_cached(model, branches_rgb.reshape(-1, 1, 63, 63, 3), device, chunk=chunk)
    branch = branch.reshape(n, 4, 17, 8, latent_dim).cpu().numpy().astype(np.float32)
    immediate = np.stack((branch[:, :, ACTION_NOOP, 0], branch[:, :, ACTION_DO, 0]), axis=2)
    # Encode the explicitly saved RGB outcomes too, so both simulator and embedding contracts are checked.
    next_encoded = encode_cached(model, next_rgb.reshape(-1, 1, 63, 63, 3), device, chunk=chunk)
    next_encoded = next_encoded.reshape(n, 4, 2, latent_dim).cpu().numpy().astype(np.float32)
    np.testing.assert_array_equal(next_rgb,branches_rgb[:,:,[ACTION_NOOP,ACTION_DO],0])
    max_diff = float(np.max(np.abs(immediate - next_encoded)))
    print(model_name, "identical RGB, max encoding difference", max_diff, flush=True)
    if not np.allclose(immediate, next_encoded, rtol=2e-5, atol=2e-5):
        raise RuntimeError(f"{model_name} immediate RGB targets do not reproduce branch embeddings")
    np.save(split_dir / f"context_{model_name}.npy", context)
    np.save(split_dir / f"next_latent_{model_name}.npy", immediate)
    np.save(split_dir / f"native_{model_name}.npy", branch)
    metadata = {"max_reencode_difference": max_diff, "model": model_name, "source_checkpoint": str(source_path),
                "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
                "encoder_projector_frozen": True, "context_shape": list(context.shape),
                "next_latent_shape": list(next_encoded.shape), "native_shape": list(branch.shape),
                "next_action_order": ["NOOP", "DO"], "branch_action_order": list(range(17)),
                "device": str(device), "chunk": chunk}
    (split_dir / f"{model_name}_cache.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def prepare_dev(out: Path, *, train_count: int | None = None, val_count: int | None = None,
                smoke: bool = False, device: str = "cpu") -> dict:
    cfg = load_config()
    if smoke:
        train_count = int(cfg["smoke"]["train_layouts"])
        val_count = int(cfg["smoke"]["val_layouts"])
        seed_train, seed_val = 115_000_000, 116_000_000
    else:
        seed_train = seed_val = None
    reports = {}
    for split, count, seed_base in (("train", train_count, seed_train), ("val", val_count, seed_val)):
        split_dir = out / split
        _, report = collect_split(split, split_dir, count=count, seed_base=seed_base, cfg=cfg)
        reports[split] = report
    overlap = exact_rgb_overlap(out / "train" / "rgb_sha256.txt", out / "val" / "rgb_sha256.txt")
    if next(iter(overlap["pairwise_exact_rgb_overlap"].values())):
        raise RuntimeError("train and validation share exact RGB frames")
    for split in ("train", "val"):
        reports[split]["rgb_overlap_with_other_dev_split"] = 0
    for model_name in MODELS:
        for split in ("train", "val"):
            encode_meta = encode_split(model_name, out / split, device=device)
            reports[split].setdefault("model_caches", {})[model_name] = encode_meta
    result = {"config_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
              "train": reports["train"], "val": reports["val"], "rgb_overlap": overlap,
              "test_data_generated": False}
    (out / "dev_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _set_trainable(model):
    trainable = ("action_encoder", "predictor", "pred_proj")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for name in trainable:
        module = getattr(model, name, None)
        if module is not None:
            for parameter in module.parameters():
                parameter.requires_grad_(True)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _named_hashes(model, prefixes: tuple[str, ...]) -> dict[str, str]:
    values = {}
    for name, tensor in model.state_dict().items():
        if name.split(".", 1)[0] in prefixes:
            data = tensor.detach().cpu().contiguous().numpy().tobytes()
            values[name] = hashlib.sha256(data).hexdigest()
    return values


def _tensor_hashes(model, trainable: bool) -> dict[str, str]:
    params = set(id(p) for p in model.parameters() if bool(p.requires_grad) == trainable)
    values = {}
    for name, tensor in model.state_dict().items():
        # State-dict tensors share storage with parameters only for parameters; buffers are frozen.
        parameter = dict(model.named_parameters()).get(name)
        if parameter is None or id(parameter) in params:
            values[name] = hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return values


def _native_loss(model, model_name: str, context, actions, target, noise_seed: int):
    """Model-native MSE or flow-matching objective over flattened sequences."""
    import torch
    import torch.nn.functional as F

    onehot = F.one_hot(actions.to(torch.long), num_classes=17).float()
    action_emb = model.action_encoder(onehot)
    if model_name == "lewm":
        predicted = model.predict(context, action_emb)
        return F.mse_loss(predicted, target)

    history = context.unsqueeze(2)
    target_4d = target.unsqueeze(2)
    generator = torch.Generator(device=context.device).manual_seed(int(noise_seed))
    noise = torch.randn(target_4d.shape, dtype=target_4d.dtype,
                        device=target_4d.device, generator=generator)
    source = model._flow_source_from_noise(history, noise)
    t = torch.rand(target.size(0), dtype=target.dtype, device=target.device, generator=generator)
    t_view = t.view(-1, 1, 1, 1)
    noisy = (1 - t_view) * source + t_view * target_4d
    target_velocity = target_4d - source
    predicted_velocity = model.predictor(noisy, history, action_emb, t)
    predicted_velocity = model._apply_token_module(model.pred_proj, predicted_velocity)
    return F.mse_loss(predicted_velocity, target_velocity)


def _generated_native_batch(context, target, state_indices):
    """Expand one layout per batch over states and all 17 first actions."""
    import torch

    state_idx = torch.as_tensor(state_indices, dtype=torch.long, device=context.device)
    selected_context = context.index_select(1, state_idx)
    selected_target = target.index_select(1, state_idx)
    n_layouts, n_states = selected_context.shape[:2]
    dim = selected_context.shape[-1]
    context_flat = selected_context[:, :, None].expand(-1, -1, 17, -1, -1).reshape(
        n_layouts * n_states * 17, 2, dim
    )
    branch_target = selected_target.reshape(n_layouts * n_states * 17, 8, dim)
    first_actions = torch.arange(17, device=context.device).view(1, 1, 17).expand(
        n_layouts, n_states, -1
    ).reshape(-1)
    if n_states == 0:
        raise ValueError("a training batch must include at least one state")
    if context.shape[-1] != dim:
        raise AssertionError("latent width changed during batch construction")
    return context_flat, first_actions, branch_target


def _native_generated_loss(model, model_name: str, context, target, state_indices,
                           noise_seed: int):
    import torch

    context_flat, first_actions, branch_target = _generated_native_batch(
        context, target, state_indices
    )
    if model_name == "lewm":
        actions = torch.stack((torch.zeros_like(first_actions), first_actions), dim=1)
        history_target = context.index_select(1, torch.as_tensor(
            state_indices, dtype=torch.long, device=context.device))[:, :, 1]
        history_target = history_target[:, :, None, :].expand(-1, -1, 17, -1).reshape(
            -1, context.shape[-1]
        )
        next_target = branch_target[:, 0]
        target_short = torch.stack((history_target, next_target), dim=1)
        return _native_loss(model, model_name, context_flat, actions, target_short, noise_seed)
    actions = torch.zeros((len(first_actions), 8), dtype=torch.long, device=context.device)
    actions[:, 0] = first_actions
    return _native_loss(model, model_name, context_flat, actions, branch_target, noise_seed)


def _predicted_effects(model, model_name: str, context, target, seed: int):
    """Return predicted and encoded DO−NOOP effects for each A–D condition."""
    import torch
    import torch.nn.functional as F

    n_layouts, n_states, history_size, dim = context.shape
    if n_states not in (2, 4) or history_size != 2:
        raise ValueError("effect objectives require A/B or A–D states with two history frames")
    pair_actions = torch.tensor([[ACTION_NOOP, ACTION_NOOP], [ACTION_NOOP, ACTION_DO]],
                                dtype=torch.long, device=context.device)
    repeated_context = context[:, :, None].expand(-1, -1, 2, -1, -1).reshape(
        n_layouts * n_states * 2, 2, dim
    )
    if model_name == "lewm":
        onehot = F.one_hot(pair_actions, num_classes=17).float()[None, None].expand(
            n_layouts, n_states, -1, -1, -1
        ).reshape(n_layouts * n_states * 2, 2, 17)
        action_emb = model.action_encoder(onehot)
        predicted = model.predict(repeated_context, action_emb)[:, -1].reshape(
            n_layouts, n_states, 2, dim
        )
    else:
        sequences = torch.zeros((2, 8), dtype=torch.long, device=context.device)
        sequences[1, 0] = ACTION_DO
        onehot = F.one_hot(sequences, num_classes=17).float()[None, None].expand(
            n_layouts, n_states, -1, -1, -1
        ).reshape(n_layouts * n_states * 2, 8, 17)
        action_emb = model.action_encoder(onehot)
        generator = torch.Generator(device=context.device).manual_seed(int(seed))
        base_noise = torch.randn((n_layouts, 8, 1, dim), dtype=context.dtype,
                                 device=context.device, generator=generator)
        noise = base_noise[:, None, None].expand(-1, n_states, 2, -1, -1, -1).reshape(
            n_layouts * n_states * 2, 8, 1, dim
        )
        history = repeated_context.unsqueeze(2)
        predicted_path = model.predict(history, action_emb, horizon=8, noise=noise)
        predicted = predicted_path[:, 0, 0].reshape(n_layouts, n_states, 2, dim)
    predicted_effect = predicted[:, :, 1] - predicted[:, :, 0]
    target_effect = target[:, :, ACTION_DO, 0] - target[:, :, ACTION_NOOP, 0]
    return predicted_effect, target_effect


def _pair_effect_loss(predicted, actual, pair: tuple[int, int]):
    import torch.nn.functional as F

    a, b = pair
    match = 0.5 * (F.mse_loss(predicted[:, a], actual[:, a]) +
                   F.mse_loss(predicted[:, b], actual[:, b]))
    contrast = F.mse_loss(predicted[:, a] - predicted[:, b], actual[:, a] - actual[:, b])
    return match + contrast, match, contrast


def auxiliary_losses(model, model_name: str, context, target, seed: int):
    """Return B-style pair auxiliary, D4 joint interaction, and component terms."""
    import torch.nn.functional as F

    predicted, actual = _predicted_effects(model, model_name, context, target, seed)
    ab, ab_match, ab_contrast = _pair_effect_loss(predicted, actual, (0, 1))
    if predicted.shape[1] == 4:
        cd, cd_match, cd_contrast = _pair_effect_loss(predicted, actual, (2, 3))
        pair_mean = 0.5 * (ab + cd)
        predicted_joint = (predicted[:, 0] - predicted[:, 1]) - (predicted[:, 2] - predicted[:, 3])
        actual_joint = (actual[:, 0] - actual[:, 1]) - (actual[:, 2] - actual[:, 3])
        joint = F.mse_loss(predicted_joint, actual_joint.detach())
    else:
        cd = cd_match = cd_contrast = joint = None
        pair_mean = ab
    return pair_mean, joint, {"ab": ab, "ab_match": ab_match, "ab_contrast": ab_contrast,
                              "cd": cd, "cd_match": cd_match, "cd_contrast": cd_contrast,
                              "pair_mean": pair_mean, "joint": joint,
                              "predicted_effects": predicted, "actual_effects": actual}


def _grad_info(loss, params, retain_graph: bool = False):
    import torch

    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph,
                                allow_unused=True, create_graph=False)
    norm_sq = torch.zeros((), device=loss.device)
    for grad in grads:
        if grad is not None:
            norm_sq = norm_sq + grad.detach().square().sum()
    return grads, torch.sqrt(norm_sq)


def _grad_cosine(left, right) -> float:
    import torch

    dot = torch.zeros((), device=next((x.device for x in left if x is not None), "cpu"))
    left_sq = torch.zeros_like(dot)
    right_sq = torch.zeros_like(dot)
    for a, b in zip(left, right):
        if a is not None:
            left_sq += a.detach().square().sum()
        if b is not None:
            right_sq += b.detach().square().sum()
        if a is not None and b is not None:
            dot += (a.detach() * b.detach()).sum()
    denominator = torch.sqrt(left_sq * right_sq).clamp_min(1e-12)
    return float((dot / denominator).cpu())


def _read_model_cache(split_dir: Path, model_name: str, device):
    import torch

    context = np.load(split_dir / f"context_{model_name}.npy", mmap_mode="r")
    target = np.load(split_dir / f"native_{model_name}.npy", mmap_mode="r")
    if context.ndim != 4 or context.shape[1:] != (4, 2, 128):
        raise ValueError(f"bad context cache shape: {context.shape}")
    if target.ndim != 5 or target.shape[1:] != (4, 17, 8, 128):
        raise ValueError(f"bad native cache shape: {target.shape}")
    return (torch.as_tensor(np.asarray(context).copy(), dtype=torch.float32, device=device),
            torch.as_tensor(np.asarray(target).copy(), dtype=torch.float32, device=device))


def _d0_cache_path(d0_root: Path, model_name: str, seed: int, smoke: bool) -> Path:
    return d0_root / model_name / ("smoke.npz" if smoke else f"{seed}.npz")


def _d0_native_loss(model, model_name: str, emb, actions, noise_seed: int):
    """Use a precomputed seed-specific batch from the original train split."""
    context = emb[:, :2]
    if model_name == "lewm":
        target = emb[:, 1:3]
        action_seq = actions[:, :2]
    else:
        target = emb[:, 2:10]
        action_seq = actions[:, 1:9]
    return _native_loss(model, model_name, context, action_seq, target, noise_seed)


def _model_eval_metrics(model, model_name: str, context, target, seed: int) -> dict:
    import torch

    with torch.no_grad():
        native = _native_generated_loss(model, model_name, context, target,
                                        [0, 1, 2, 3], seed)
        pair, joint, parts = auxiliary_losses(model, model_name, context, target, seed + 1)
        predicted, actual = parts["predicted_effects"], parts["actual_effects"]
        per_state = ((predicted - actual).square().mean(dim=(0, 2))).cpu().tolist()
        if joint is not None:
            predicted_joint = (predicted[:, 0] - predicted[:, 1]) - (predicted[:, 2] - predicted[:, 3])
            actual_joint = (actual[:, 0] - actual[:, 1]) - (actual[:, 2] - actual[:, 3])
            squared_error = float((predicted_joint - actual_joint).square().sum())
            target_energy = float(actual_joint.square().sum())
            joint_score = 100.0 * (1.0 - squared_error / target_energy) if target_energy > 1e-12 else None
        else:
            squared_error = target_energy = joint_score = None
        joint_error = float(joint) if joint is not None else None
        return {"native_loss": float(native), "pair_auxiliary_loss": float(pair),
                "ab_pair_loss": float(parts["ab"]),
                "cd_pair_loss": float(parts["cd"]) if parts["cd"] is not None else None,
                "joint_error_mse": joint_error, "joint_squared_error": squared_error,
                "joint_target_energy": target_energy, "joint_score_percent": joint_score,
                "individual_effect_mse_A_B_C_D": [float(x) for x in per_state]}


def fit_arm(model_name: str, arm: str, seed: int, data_dir: Path, d0_root: Path,
            out: Path, updates: int = 500, device: str = "cpu", *, smoke: bool = False,
            layout_limit: int | None = None) -> dict:
    """Train one arm from the original checkpoint, with only dynamics/action modules trainable."""
    import torch
    from train_model import build_model

    if model_name not in MODELS or arm not in ARMS:
        raise ValueError(f"unknown model/arm {model_name}/{arm}")
    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    checkpoint_path = out / f"{model_name}.pt"
    summary_path = out / "training_summary.json"
    if checkpoint_path.exists():
        if not summary_path.exists():
            raise FileExistsError(f"checkpoint exists without a summary; refusing retrain: {checkpoint_path}")
        existing = json.loads(summary_path.read_text())
        if int(existing.get("updates", -1)) == int(updates) and existing.get("seed") == int(seed):
            existing["skipped_existing"] = True
            return existing
        raise FileExistsError(f"refusing to overwrite an existing checkpoint at {checkpoint_path}")
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    source_path = ROOT / cfg["pretrained_checkpoint"][model_name]
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    model_cfg = source["metadata"]["config"]
    model = build_model(model_name, model_cfg).to(device_obj)
    model.load_state_dict(source["model"])
    model.eval()
    trainable = _set_trainable(model)
    if not trainable:
        raise RuntimeError(f"no trainable parameters for {model_name}")
    frozen_before = _named_hashes(model, ("encoder", "projector"))
    trainable_before = {name: parameter.detach().cpu().clone()
                        for name, parameter in model.named_parameters() if parameter.requires_grad}

    context = target = None
    if arm == "D0":
        d0_path = _d0_cache_path(d0_root, model_name, seed, smoke)
        if not d0_path.exists():
            raise FileNotFoundError(f"D0 cache missing: {d0_path}")
        with np.load(d0_path, allow_pickle=False) as archive:
            emb_all = np.asarray(archive["emb"], dtype=np.float32)
            action_all = np.asarray(archive["actions"], dtype=np.int64)
        expected_length = 3 if model_name == "lewm" else 10
        if emb_all.ndim != 4 or emb_all.shape[1:] != (68, expected_length, 128):
            raise ValueError(f"bad D0 embedding shape in {d0_path}: {emb_all.shape}")
        if action_all.shape != emb_all.shape[:2] + (expected_length - 1,):
            raise ValueError(f"bad D0 action shape in {d0_path}: {action_all.shape}")
        if len(emb_all) < updates:
            raise ValueError(f"D0 cache has {len(emb_all)} updates, needs {updates}")
        emb_all = torch.as_tensor(emb_all[:updates].copy(), dtype=torch.float32, device=device_obj)
        action_all = torch.as_tensor(action_all[:updates].copy(), dtype=torch.long, device=device_obj)
        train_layouts = 0
        native_action_counts = action_all[:, :, :2] if model_name == "lewm" else action_all[:, :, 1:9]
        action_counts = np.bincount(native_action_counts.cpu().numpy().reshape(-1), minlength=17).tolist()
    else:
        context, target = _read_model_cache(data_dir / "train", model_name, device_obj)
        if layout_limit is not None:
            context, target = context[:layout_limit], target[:layout_limit]
        train_layouts = len(context)
        action_counts = [int(updates * 4) for _ in range(17)]

    optimizer = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=1e-4)
    torch.manual_seed(seed)
    data_rng = np.random.default_rng(seed + 220_001)
    if context is not None:
        calibration = list(cfg["calibration_layout_indices"])
        calibration = [index for index in calibration if index < len(context)]
        if not calibration:
            calibration = list(range(min(1, len(context))))
        calibration_ids = torch.as_tensor(calibration, dtype=torch.long, device=device_obj)
        calibration_context = context.index_select(0, calibration_ids)
        calibration_target = target.index_select(0, calibration_ids)
        states_for_native = [0, 1, 0, 1] if arm == "D1" else [0, 1, 2, 3]
        calibration_native = _native_generated_loss(
            model, model_name, calibration_context, calibration_target, states_for_native, seed + 77
        )
        grad_native, norm_native = _grad_info(calibration_native, trainable, retain_graph=True)
        if arm in ("D1", "D3", "D4"):
            if arm == "D1":
                state_ids = torch.tensor([0, 1], device=device_obj)
                effect_context = calibration_context.index_select(1, state_ids)
                effect_target = calibration_target.index_select(1, state_ids)
            else:
                effect_context, effect_target = calibration_context, calibration_target
            pair_loss, joint_loss, parts = auxiliary_losses(
                model, model_name, effect_context, effect_target, seed + 78
            )
            weighted_source = pair_loss + joint_loss if arm == "D4" else pair_loss
            grad_aux, norm_aux = _grad_info(weighted_source, trainable, retain_graph=True)
            weight = float((0.25 * norm_native / norm_aux.clamp_min(1e-12)).detach().cpu())
            calibration_details = {"native_grad_norm": float(norm_native),
                                   "weighted_aux_unscaled_grad_norm": float(norm_aux),
                                   "auxiliary_weight": weight,
                                   "native_aux_grad_cosine": _grad_cosine(grad_native, grad_aux),
                                   "pair_loss": float(pair_loss.detach()),
                                   "joint_loss": float(joint_loss.detach()) if joint_loss is not None else None}
            if model_name in ("lewm", "flow_jepa"):
                component_norms = {}
                for part_name in ("ab", "cd", "joint"):
                    part = parts.get(part_name)
                    if part is not None:
                        _, part_norm = _grad_info(part, trainable, retain_graph=True)
                        component_norms[part_name] = float(part_norm)
                calibration_details["component_grad_norms"] = component_norms
        else:
            weight = 0.0
            calibration_details = {"native_grad_norm": float(norm_native), "auxiliary_weight": 0.0}
    else:
        weight = 0.0
        calibration_details = {"native_grad_norm": None, "auxiliary_weight": 0.0,
                               "calibration": "not applicable to original-data D0"}

    logs = []
    started = time.perf_counter()
    permutation = np.arange(train_layouts, dtype=np.int64) if train_layouts else None
    for step in range(updates):
        if arm == "D0":
            native = _d0_native_loss(model, model_name, emb_all[step], action_all[step],
                                     seed + step * 31 + 100_003)
            auxiliary = joint = None
        else:
            if step % train_layouts == 0:
                permutation = data_rng.permutation(train_layouts)
            layout_ids = torch.as_tensor([int(permutation[step % train_layouts])],
                                         dtype=torch.long, device=device_obj)
            batch_context = context.index_select(0, layout_ids)
            batch_target = target.index_select(0, layout_ids)
            state_ids = [0, 1, 0, 1] if arm == "D1" else [0, 1, 2, 3]
            native = _native_generated_loss(
                model, model_name, batch_context, batch_target, state_ids,
                seed + step * 31 + 100_003
            )
            auxiliary = joint = None
            parts = None
            if arm in ("D1", "D3", "D4"):
                if arm == "D1":
                    effect_context = batch_context[:, :2]
                    effect_target = batch_target[:, :2]
                else:
                    effect_context, effect_target = batch_context, batch_target
                pair_loss, joint_loss, parts = auxiliary_losses(
                    model, model_name, effect_context, effect_target,
                    seed + step * 31 + 900_007
                )
                auxiliary = pair_loss + joint_loss if arm == "D4" else pair_loss
                joint = joint_loss
        loss = native + weight * auxiliary if auxiliary is not None else native
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == updates:
            row = {"step": step + 1, "native_loss": float(native.detach()),
                   "auxiliary_loss": float(auxiliary.detach()) if auxiliary is not None else None,
                   "joint_loss": float(joint.detach()) if joint is not None else None,
                   "combined_loss": float(loss.detach()), "auxiliary_weight": weight}
            if arm in ("D1", "D3", "D4") and parts is not None:
                row.update({"ab_loss": float(parts["ab"].detach()),
                            "cd_loss": float(parts["cd"].detach()) if parts["cd"] is not None else None,
                            "ab_match": float(parts["ab_match"].detach()),
                            "ab_contrast": float(parts["ab_contrast"].detach()),
                            "cd_match": float(parts["cd_match"].detach()) if parts["cd_match"] is not None else None,
                            "cd_contrast": float(parts["cd_contrast"].detach()) if parts["cd_contrast"] is not None else None})
            logs.append(row)
            print(json.dumps({"phase": "d_training", "model": model_name, "arm": arm,
                              "seed": seed, **row}), flush=True)
    training_seconds = time.perf_counter() - started

    frozen_after = _named_hashes(model, ("encoder", "projector"))
    trainable_changed = [name for name, before in trainable_before.items()
                         if not torch.equal(before, dict(model.named_parameters())[name].detach().cpu())]
    module_names = sorted({name.split(".", 1)[0] for name in trainable_before})
    module_update_status = {
        module_name: {"parameter_tensors": sum(name.split(".", 1)[0] == module_name
                                                 for name in trainable_before),
                      "changed_tensors": sum(name in trainable_changed and
                                               name.split(".", 1)[0] == module_name
                                               for name in trainable_before)}
        for module_name in module_names
    }
    frozen_ok = frozen_before == frozen_after
    if not frozen_ok:
        raise RuntimeError(f"frozen visual parameters changed in {model_name}/{arm}")
    if updates > 0 and not trainable_changed:
        raise RuntimeError(f"trainable dynamics parameters did not change in {model_name}/{arm}")
    if updates > 0 and any(row["changed_tensors"] == 0 for row in module_update_status.values()):
        raise RuntimeError(f"one or more trainable modules did not update in {model_name}/{arm}: {module_update_status}")
    checkpoint = {"model": model.state_dict(), "metadata": {
        "model": model_name, "config": model_cfg, "arm": arm, "seed": int(seed),
        "updates": int(updates), "initial_checkpoint": str(source_path),
        "initial_checkpoint_sha256": source_hash, "encoder_projector_frozen": frozen_ok,
        "frozen_hashes": frozen_after, "trainable_parameter_count": len(trainable),
        "trainable_parameter_names_changed": trainable_changed,
        "data_dir": str(data_dir), "device": str(device_obj)}}
    torch.save(checkpoint, checkpoint_path)
    with (out / "training_metrics.csv").open("w", newline="") as stream:
        fields = sorted({key for row in logs for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(logs)
    summary = {"model": model_name, "arm": arm, "seed": int(seed), "updates": int(updates),
               "training_seconds": training_seconds,
               "seconds_per_update": training_seconds / max(1, updates),
               "auxiliary_calibration": calibration_details,
               "frozen_hashes_unchanged": frozen_ok,
               "trainable_parameter_names_changed": trainable_changed,
               "trainable_module_updates": module_update_status,
               "sequences_per_update": 68,
               "realized_action_counts": action_counts,
               "data_unique_states_per_layout": (2 if arm == "D1" else 4) if arm != "D0" else None,
               "data_repetitions_per_unique_state": 2 if arm == "D1" else (1 if arm != "D0" else None),
               "successful_do_count_per_update": (2 if arm == "D1" else (1 if arm in ("D2", "D3", "D4") else None)),
               "do_branch_count_per_update": 4 if arm != "D0" else None,
               "successful_do_rate": (0.5 if arm == "D1" else (0.25 if arm in ("D2", "D3", "D4") else None)),
               "training_layouts": train_layouts,
               "checkpoint": str(checkpoint_path)}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_seed(seed: int, data_dir: Path = RUNS / "dev", d0_root: Path = RUNS / "d0",
             out: Path = RUNS, updates: int = 500, device: str = "cuda") -> dict:
    """Run the five-arm paired seed; every arm starts from its original model checkpoint."""
    final_summary = out / "main" / str(seed) / "seed_summary.json"
    if final_summary.exists():
        return json.loads(final_summary.read_text())
    results = {}
    for model_name in MODELS:
        for arm in ARMS:
            arm_out = out / "main" / str(seed) / model_name / arm
            results[f"{model_name}/{arm}"] = fit_arm(
                model_name, arm, seed, data_dir, d0_root, arm_out,
                updates=updates, device=device, smoke=False
            )
    summary = {"seed": int(seed), "models": list(MODELS), "arms": list(ARMS),
               "updates_per_run": int(updates), "runs": results,
               "elapsed_seconds": float(sum(r.get("training_seconds", 0.0) for r in results.values()))}
    final_summary.parent.mkdir(parents=True, exist_ok=True)
    final_summary.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_smoke(data_dir: Path = RUNS / "smoke", d0_root: Path = RUNS / "d0",
              out: Path = RUNS / "smoke" / "training", updates: int = 2,
              device: str = "cuda") -> dict:
    """Short cached-embedding run for both models and all five arms."""
    final_summary = out / "smoke_summary.json"
    if final_summary.exists():
        return json.loads(final_summary.read_text())
    results = {}
    for model_name in MODELS:
        for arm in ARMS:
            arm_out = out / "3072" / model_name / arm
            results[f"{model_name}/{arm}"] = fit_arm(
                model_name, arm, 3072, data_dir, d0_root, arm_out,
                updates=updates, device=device, smoke=True, layout_limit=3
            )
    seconds_per_update = {
        model_name: float(np.mean([results[f"{model_name}/{arm}"]["seconds_per_update"]
                                   for arm in ARMS]))
        for model_name in MODELS
    }
    budget = {model_name: seconds_per_update[model_name] * 500 * 15 for model_name in MODELS}
    summary = {"mode": "cached_smoke", "seed": 3072, "updates_per_arm": updates,
               "device": device, "runs": results, "seconds_per_update_by_model": seconds_per_update,
               "estimated_full_grid_train_seconds_by_model": budget,
               "estimated_full_grid_train_hours": sum(budget.values()) / 3600,
               "estimate_scope": "30 main runs only; excludes data generation, D0 cache and D4 memorization"}
    out.mkdir(parents=True, exist_ok=True)
    final_summary.parent.mkdir(parents=True, exist_ok=True)
    final_summary.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_memorization(data_dir: Path = RUNS / "dev", out: Path = RUNS / "memorization",
                     updates: int = 500, device: str = "cuda") -> dict:
    """Run and discard the D4 fit check on eight training layouts per model."""
    import torch
    from train_model import build_model

    final_summary = out / "memorization_summary.json"
    if final_summary.exists():
        return json.loads(final_summary.read_text())
    results = {}
    for model_name in MODELS:
        cache_context, cache_target = _read_model_cache(data_dir / "train", model_name, device)
        context, target = cache_context[:8], cache_target[:8]
        _, source_state, source_path = _load_source(model_name)
        model_cfg = source_state["metadata"]["config"]
        initial = build_model(model_name, model_cfg).to(device)
        initial.load_state_dict(source_state["model"])
        initial.eval()
        trainable = _set_trainable(initial)
        initial_metrics = _model_eval_metrics(initial, model_name, context, target, 3072 + 17)
        del initial, trainable
        result = fit_arm(model_name, "D4", 3072, data_dir, RUNS / "d0",
                         out / model_name / "D4", updates=updates, device=device,
                         layout_limit=8)
        trained = torch.load(out / model_name / "D4" / f"{model_name}.pt",
                             map_location=device, weights_only=False)
        model = build_model(model_name, model_cfg).to(device)
        model.load_state_dict(trained["model"])
        model.eval()
        final_metrics = _model_eval_metrics(model, model_name, context, target, 3072 + 17)
        results[model_name] = {"initial": initial_metrics, "final": final_metrics,
                              "training": result, "checkpoint_discarded": True}
        (out / model_name / "D4" / f"{model_name}.pt").unlink(missing_ok=True)
        training_summary_path = out / model_name / "D4" / "training_summary.json"
        if training_summary_path.exists():
            training_summary = json.loads(training_summary_path.read_text())
            training_summary["checkpoint_discarded_after_memorization_check"] = True
            training_summary_path.write_text(json.dumps(training_summary, indent=2) + "\n")
    summary = {"mode": "d4_memorization", "training_layouts": 8,
               "updates": int(updates), "results": results,
               "conclusion_scope": "train-fit sanity check only; these weights are not grid checkpoints"}
    out.mkdir(parents=True, exist_ok=True)
    final_summary.parent.mkdir(parents=True, exist_ok=True)
    final_summary.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare-dev", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--memorization", action="store_true")
    modes.add_argument("--run-seed", type=int, choices=(3072, 3073, 3074))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--d0-root", type=Path, default=RUNS / "d0")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--updates", type=int, default=None)
    args = parser.parse_args(argv)
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable")
    if args.prepare_dev:
        data_dir = args.out or RUNS / "dev"
        result = prepare_dev(data_dir, device=args.device)
    elif args.smoke:
        result = run_smoke(args.data_dir or RUNS / "smoke", args.d0_root,
                           args.out or RUNS / "smoke" / "training",
                           args.updates or 2, args.device)
    elif args.memorization:
        result = run_memorization(args.data_dir or RUNS / "dev",
                                  args.out or RUNS / "memorization",
                                  args.updates or 500, args.device)
    else:
        result = run_seed(int(args.run_seed), args.data_dir or RUNS / "dev",
                          args.d0_root, args.out or RUNS,
                          args.updates or 500, args.device)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




