"""Frozen four-condition DO effect test: pickaxe response when facing stone."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from craftax.craftax_classic.constants import Action, BlockType as B
from craftax.craftax_classic.envs.craftax_state import Inventory
from failure_localization import checkpoints
from first_action_probe import randomize_background
from goal_heads import batch_encode
from mechanics_eval.scenarios import Engine, catalog, u8
from planning_eval import LatentModelAdapter
from train_model import build_model

RUNS = ROOT / "runs"
HORIZON = 8
LATENT_DIM = 128
SAMPLES = {"lewm": 1, "flow_jepa": 4}
VERSIONS = ("original", "B_control", "B_aux")
OFFSETS = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}
# Craftax direction values are west/east/north/south, respectively.
TURN_LEFT = {1: 4, 4: 2, 2: 3, 3: 1}
TURN_RIGHT = {1: 3, 3: 2, 2: 4, 4: 1}
CONDITION_NAMES = ("A_stone_with_pickaxe", "B_stone_without_pickaxe",
                   "C_grass_with_pickaxe", "D_grass_without_pickaxe")
ACTION_SEQUENCES = np.zeros((2, HORIZON), dtype=np.int64)
ACTION_SEQUENCES[1, 0] = int(Action.DO.value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_digest(frame: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest()


def _set_inventory(state, **updates):
    fields = {name: int(getattr(state.inventory, name))
              for name in state.inventory.__dataclass_fields__}
    fields.update(updates)
    return state.replace(inventory=Inventory(**fields))


def layout_directions(index: int, smoke: bool = False):
    stone_direction = 1 + (index % 4)
    if smoke:
        turn = "left" if index % 2 == 0 else "right"
    else:
        turn = "left" if (index // 4) % 2 == 0 else "right"
    grass_direction = (TURN_LEFT if turn == "left" else TURN_RIGHT)[stone_direction]
    return stone_direction, grass_direction, turn


def _condition_states(base, stone_direction: int, grass_direction: int, swap: bool):
    stone_dir = grass_direction if swap else stone_direction
    grass_dir = stone_direction if swap else grass_direction
    grid = base.map
    for row_delta, col_delta in OFFSETS.values():
        grid = grid.at[32 + row_delta, 32 + col_delta].set(B.GRASS.value)
    sr, sc = OFFSETS[stone_dir]
    gr, gc = OFFSETS[grass_dir]
    grid = grid.at[32 + sr, 32 + sc].set(B.STONE.value)
    grid = grid.at[32 + gr, 32 + gc].set(B.GRASS.value)
    states = []
    for condition in range(4):
        facing = stone_dir if condition in (0, 1) else grass_dir
        has_pickaxe = condition in (0, 2)
        state = base.replace(map=grid, player_direction=facing)
        state = _set_inventory(state, stone=0, wood_pickaxe=int(has_pickaxe),
                               stone_pickaxe=0, iron_pickaxe=0)
        states.append(state)
    return states, stone_dir, grass_dir


def collect_layouts(layout_count: int, seed_base: int, smoke: bool = False):
    """Return raw contexts, actual NOOP/DO frames, counts and layout metadata."""
    import jax

    engine = Engine()
    specs = {spec.name: spec for spec in catalog()}
    contexts = np.empty((layout_count, 2, 4, 2, 63, 63, 3), dtype=np.uint8)
    real_frames = np.empty_like(contexts)
    before = np.empty((layout_count, 2, 4), dtype=np.int32)
    after = np.empty((layout_count, 2, 4, 2), dtype=np.int32)
    records, checks = [], []
    for layout in range(layout_count):
        seed = int(seed_base + layout)
        stone_direction, grass_direction, turn = layout_directions(layout, smoke)
        base = randomize_background(engine.construct(specs["gather_stone"], seed, context=2), seed)
        root_key = jax.random.PRNGKey(seed + 500_000)
        quartet_directions = []
        for quartet in range(2):
            states, stone_dir, grass_dir = _condition_states(
                base, stone_direction, grass_direction, swap=bool(quartet)
            )
            quartet_directions.append({"stone": stone_dir, "grass": grass_dir})
            for condition, state in enumerate(states):
                contexts[layout, quartet, condition, 0] = u8(engine.render(state))
                _, context_state, _, _, _ = engine.step(
                    jax.random.fold_in(root_key, 0), state, Action.NOOP.value
                )
                contexts[layout, quartet, condition, 1] = u8(engine.render(context_state))
                before[layout, quartet, condition] = int(context_state.inventory.stone)
                inventory_before = {
                    name: int(getattr(context_state.inventory, name))
                    for name in context_state.inventory.__dataclass_fields__
                }
                tile_row, tile_col = 32 + OFFSETS[stone_dir][0], 32 + OFFSETS[stone_dir][1]
                tile_before = int(context_state.map[tile_row, tile_col])
                for action_index, action in enumerate((Action.NOOP.value, Action.DO.value)):
                    _, next_state, _, _, _ = engine.step(
                        jax.random.fold_in(root_key, 1), context_state, int(action)
                    )
                    real_frames[layout, quartet, condition, action_index] = u8(engine.render(next_state))
                    after[layout, quartet, condition, action_index] = int(next_state.inventory.stone)
                    if action_index == 1:
                        changed = {
                            name: int(getattr(next_state.inventory, name)) - value
                            for name, value in inventory_before.items()
                            if int(getattr(next_state.inventory, name)) != value
                        }
                        tile_after = int(next_state.map[tile_row, tile_col])
                        expected = condition == 0
                        actual = int(next_state.inventory.stone) > int(context_state.inventory.stone)
                        if actual != expected:
                            raise RuntimeError(
                                f"layout {seed}, quartet {quartet}, {CONDITION_NAMES[condition]} "
                                f"DO gain={actual}, expected={expected}"
                            )
                        unexpected = {name: delta for name, delta in changed.items()
                                      if not (name == "stone" and expected and delta == 1)}
                        checks.append({"layout": layout, "seed": seed, "quartet": quartet,
                            "condition": CONDITION_NAMES[condition], "stone_facing": stone_dir,
                            "grass_facing": grass_dir, "player_facing": int(state.player_direction),
                            "wood_pickaxe": int(state.inventory.wood_pickaxe),
                            "before_stone": int(context_state.inventory.stone),
                            "after_stone_do": int(next_state.inventory.stone),
                            "expected_gain": int(expected), "actual_gain": int(actual),
                            "stone_tile_before": tile_before, "stone_tile_after_do": tile_after,
                            "changed_inventory": json.dumps(changed, sort_keys=True),
                            "unexpected_inventory_changes": json.dumps(unexpected, sort_keys=True)})
                if before[layout, quartet, condition] != 0:
                    raise RuntimeError(f"nonzero starting stone at seed {seed}")
        records.append({"seed": seed, "stone_direction": int(stone_direction),
                        "grass_direction": int(grass_direction), "turn": turn,
                        "quartets": quartet_directions, "condition_order": list(CONDITION_NAMES),
                        "swap_quartet_2": True})
    return contexts, real_frames, before, after, records, checks


def _load_adapter_no_head(model_name: str, checkpoint_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = checkpoint["metadata"]["config"]
    model = build_model(model_name, cfg)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("world model was not frozen")
    adapter = LatentModelAdapter(model_name, model, torch.nn.Identity(), cfg, torch.device("cpu"))
    return adapter, cfg


def _hash_visual_space(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        if key.split(".", 1)[0] in {"encoder", "projector"}:
            digest.update(key.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _encode_real(model, frames: np.ndarray, chunk: int = 64) -> np.ndarray:
    arrays = []
    flat = frames.reshape(-1, 1, 63, 63, 3)
    for start in range(0, len(flat), chunk):
        arrays.append(batch_encode(model, flat[start:start + chunk], torch.device("cpu")).numpy())
    return np.concatenate(arrays, axis=0).reshape(*frames.shape[:4], LATENT_DIM).astype(np.float32)


def _predict_layout(adapter, context_frames: np.ndarray, seed: int, samples: int):
    """Use the production per-scene adapter with only NOOP/DO action candidates."""
    prediction = adapter.predict(context_frames, [0, 0], ACTION_SEQUENCES, samples, int(seed))
    if prediction.shape != (2, samples, HORIZON, LATENT_DIM):
        raise ValueError(f"unexpected native prediction shape {tuple(prediction.shape)}")
    return prediction[:, :, 0].cpu().numpy().astype(np.float32, copy=False)


def pretraining_overlap_status():
    mmap_path = ROOT / "data" / "train.npz.frames.npy"
    if not mmap_path.exists():
        return {"status": "pending", "reason": f"mmap not found at {mmap_path}"}
    return {"status": "pending", "mmap": str(mmap_path),
            "reason": "experiment_c_metrics.py checks rgb_sha256.txt against this 500250-frame mmap"}


def _file_hashes(frames: np.ndarray):
    flattened = np.ascontiguousarray(frames).reshape(-1, 63, 63, 3)
    return sorted({frame_digest(frame) for frame in flattened})


def _prior_hashes():
    paths = {
        "A_train": RUNS / "counterfactual-full" / "train_counterfactuals.npz",
        "A_eval": RUNS / "counterfactual-full" / "eval_counterfactuals.npz",
        "B_train": RUNS / "interaction-full" / "train_matched_pairs.npz",
        "B_eval": RUNS / "interaction-full" / "eval_matched_pairs.npz",
        "old_103m": RUNS / "failure-localization" / "full" / "fresh_matched_pairs.npz",
    }
    result = {}
    for name, path in paths.items():
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as archive:
            hashes = set()
            for field in ("contexts", "branch_frames"):
                if field in archive.files:
                    hashes.update(_file_hashes(archive[field]))
        result[name] = hashes
    scene_hash_dir = RUNS / "scene-effects" / "full" / "rgb_hashes"
    if scene_hash_dir.exists():
        result["scene_effects_full"] = set()
        for path in scene_hash_dir.glob("*.txt"):
            result["scene_effects_full"].update(x for x in path.read_text().splitlines() if x)
    return result


def _save_grid(out: Path, contexts: np.ndarray, real_frames: np.ndarray):
    from PIL import Image, ImageDraw

    cell, margin, header = 126, 4, 18
    image = Image.new("RGB", (margin + 4 * (cell + margin), header + 4 * (cell + margin)), "white")
    draw = ImageDraw.Draw(image)
    layout, images, labels = 0, [], []
    for quartet in range(2):
        for condition, name in enumerate(("A", "B", "C", "D")):
            images.append(contexts[layout, quartet, condition, 0])
            labels.append(f"q{quartet} {name} state")
            images.append(real_frames[layout, quartet, condition, 1])
            labels.append(f"q{quartet} {name} DO")
    for index, (frame, label) in enumerate(zip(images, labels)):
        row, col = divmod(index, 4)
        x, y = margin + col * (cell + margin), header + row * (cell + margin)
        draw.text((x, y - 15), label, fill="black")
        image.paste(Image.fromarray(frame).resize((cell, cell), Image.Resampling.NEAREST), (x, y))
    path = out / "example_grid.png"
    image.save(path)
    return path


def _save_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out: Path, smoke: bool = False):
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    layouts_count = 8 if smoke else 80
    seed_base = 109_000_000 if smoke else 108_000_000
    torch.set_num_threads(4)
    manifest = {
        "status": "running", "smoke": bool(smoke), "layouts": layouts_count,
        "seed_base": seed_base, "conditions": list(CONDITION_NAMES),
        "quartets": ["stone at stone_direction", "stone/grass positions swapped"],
        "actions": ["NOOP", "DO"], "sequence": "first action then seven NOOPs",
        "flow_euler_steps": 8, "flow_samples": 4, "lewm_samples": 1,
        "extra_layouts": min(16, layouts_count), "extra_flow_samples": 16,
        "noise_policy": "same seed per base layout across quartets and conditions; adapter shares each draw across NOOP/DO; seeds differ by layout",
        "checkpoint_hashes": {}, "inference_checks": [], "files": {}, "overlap": {},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    contexts, real_frames, before, after, layouts, checks = collect_layouts(layouts_count, seed_base, smoke)
    if len({r["seed"] for r in layouts}) != layouts_count:
        raise RuntimeError("layout seeds are not unique")
    directions = {str(direction): sum(r["stone_direction"] == direction for r in layouts)
                  for direction in range(1, 5)}
    turn_counts = {turn: sum(r["turn"] == turn for r in layouts) for turn in ("left", "right")}
    if not smoke and (set(directions.values()) != {20} or set(turn_counts.values()) != {40}):
        raise RuntimeError(f"full layout directions/turns are unbalanced: {directions}, {turn_counts}")
    (out / "layouts.json").write_text(json.dumps(layouts, indent=2) + "\n")
    manifest["direction_counts"], manifest["turn_counts"] = directions, turn_counts
    manifest["outcome_checks"] = checks
    manifest["starting_stone_all_zero"] = bool(np.all(before == 0))
    manifest["expected_success_count"] = int(layouts_count * 2)
    manifest["actual_success_count"] = int(np.sum(after[..., 1] > before))
    if manifest["actual_success_count"] != manifest["expected_success_count"]:
        raise RuntimeError("DO simulator labels do not match the two A conditions per layout")

    all_frames = np.concatenate((contexts.reshape(-1, 63, 63, 3),
                                 real_frames.reshape(-1, 63, 63, 3)), axis=0)
    hashes = _file_hashes(all_frames)
    hash_path = out / "rgb_sha256.txt"
    hash_path.write_text("\n".join(hashes) + "\n")
    manifest["rgb_hash_count"] = len(hashes)
    manifest["rgb_hash_file"] = str(hash_path)
    _save_csv(out / "checks.csv", checks)
    manifest["files"]["layouts"] = {"path": str(out / "layouts.json"),
                                     "sha256": sha256_file(out / "layouts.json")}
    manifest["files"]["rgb_sha256"] = {"path": str(hash_path), "count": len(hashes),
                                        "sha256": sha256_file(hash_path)}

    prior_hashes = _prior_hashes()
    manifest["overlap"] = {name: len(set(hashes) & old) for name, old in prior_hashes.items()}
    manifest["overlap"]["pretraining_500250"] = pretraining_overlap_status()
    manifest["overlap"]["pretraining_seed_overlap"] = "unverifiable: source seeds are not present locally"

    adapters = {}
    for model_name in ("lewm", "flow_jepa"):
        paths = checkpoints(model_name)
        reference_hash = None
        for version in VERSIONS:
            adapter, cfg = _load_adapter_no_head(model_name, paths[version])
            visual_hash = _hash_visual_space(adapter.model)
            if reference_hash is None:
                reference_hash = visual_hash
            elif visual_hash != reference_hash:
                raise RuntimeError(f"encoder/projector changed across {model_name} B checkpoints")
            adapters[(model_name, version)] = adapter
            manifest["checkpoint_hashes"][f"{model_name}/{version}"] = {
                "path": str(paths[version]), "sha256": sha256_file(paths[version]),
                "visual_latent_hash": visual_hash, "matches_original": True,
                "flow_steps": int(getattr(adapter.model, "num_flow_steps", 0)),
                "head_loaded": False, "parameters_frozen": True,
            }

    for model_name in ("lewm", "flow_jepa"):
        original_model = adapters[(model_name, "original")].model
        real = _encode_real(original_model, real_frames)
        real_path = out / f"{model_name}_real.npy"
        np.save(real_path, real, allow_pickle=False)
        manifest["files"][f"{model_name}_real"] = {
            "path": str(real_path), "shape": list(real.shape), "dtype": str(real.dtype),
            "sha256": sha256_file(real_path)}

    for model_name in ("lewm", "flow_jepa"):
        samples = SAMPLES[model_name]
        for version in VERSIONS:
            adapter = adapters[(model_name, version)]
            predicted = np.empty((layouts_count, 2, 4, 2, samples, LATENT_DIM), dtype=np.float32)
            for layout in range(layouts_count):
                for quartet in range(2):
                    for condition in range(4):
                        predicted[layout, quartet, condition] = _predict_layout(
                            adapter, contexts[layout, quartet, condition],
                            int(layouts[layout]["seed"]), samples
                        )
                if layout == 0:
                    values = predicted[layout, 0]
                    manifest["inference_checks"].append({
                        "model": model_name, "version": version,
                        "layout_seed": int(layouts[layout]["seed"]),
                        "shape": list(values.shape), "finite": bool(np.isfinite(values).all()),
                        "max_effect_norm": float(np.linalg.norm(values[:, 1] - values[:, 0], axis=-1).max()),
                    })
                if layout % 8 == 0 or layout == layouts_count - 1:
                    print(f"inferred {model_name}/{version} layout {layout + 1}/{layouts_count}", flush=True)
            path = out / f"{model_name}_{version}.npy"
            np.save(path, predicted, allow_pickle=False)
            manifest["files"][f"{model_name}_{version}"] = {
                "path": str(path), "shape": list(predicted.shape), "dtype": str(predicted.dtype),
                "sha256": sha256_file(path)}
            if model_name == "flow_jepa":
                extra_count = min(16, layouts_count)
                extra = np.empty((extra_count, 2, 4, 2, 16, LATENT_DIM), dtype=np.float32)
                for layout in range(extra_count):
                    for quartet in range(2):
                        for condition in range(4):
                            extra[layout, quartet, condition] = _predict_layout(
                                adapter, contexts[layout, quartet, condition],
                                int(layouts[layout]["seed"]), 16
                            )
                extra[..., :4, :] = predicted[:extra_count]
                path = out / f"{model_name}_{version}_extra.npy"
                np.save(path, extra, allow_pickle=False)
                manifest["files"][f"{model_name}_{version}_extra"] = {
                    "path": str(path), "shape": list(extra.shape), "dtype": str(extra.dtype),
                    "sha256": sha256_file(path), "first_four_equal": True}
                print(f"inferred {model_name}/{version} extra {extra_count} layouts x 16 draws", flush=True)

    grid_path = _save_grid(out, contexts, real_frames)
    manifest["files"]["example_grid"] = {"path": str(grid_path), "sha256": sha256_file(grid_path)}
    manifest["status"] = "complete"
    manifest["elapsed_seconds"] = round(time.time() - started, 2)
    manifest["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or RUNS / "experiment-c" / ("smoke" if args.smoke else "full")
    run(out, args.smoke)


if __name__ == "__main__":
    main()
