"""Collect a small, labeled Craftax-Classic wood/stone dataset.

Run with the repository's Craftax/JAX environment:
    python experiments/lewm_flow_jepa/collect_labeled.py --out data/labeled_goals.npz

Each episode is a controlled intervention using the same real Craftax rules as
mechanics_eval. Episode identity is retained for leak-free splits. `actions`
are incoming actions aligned with each saved observation; actions[:, 0] is the
reset observation's NOOP sentinel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from mechanics_eval.scenarios import Engine, catalog, u8


def split_rgb_overlap(frames: np.ndarray, goals: np.ndarray, seed: int = 90210,
                      val_fraction: float = .2, groups=None) -> dict:
    """Count exact RGB duplicates across the same goal-stratified episode split as goal_heads."""
    rng = np.random.default_rng(seed)
    train_eps, val_eps = [], []
    groups = np.arange(len(goals)) if groups is None else np.asarray(groups)
    for goal_id in np.unique(goals):
        group_ids = np.unique(groups[goals == goal_id])
        rng.shuffle(group_ids)
        n_val = max(1, round(len(group_ids) * val_fraction))
        val_groups = set(group_ids[:n_val].tolist())
        val_eps.extend(np.flatnonzero((goals == goal_id) & np.isin(groups, list(val_groups))).tolist())
        train_eps.extend(np.flatnonzero((goals == goal_id) & ~np.isin(groups, list(val_groups))).tolist())

    def hashes(ids):
        return {hashlib.sha256(frame.tobytes()).digest() for ep in ids for frame in frames[ep]}

    train_hashes, val_hashes = hashes(train_eps), hashes(val_eps)
    return {"train_unique_rgb_frames": len(train_hashes),
            "validation_unique_rgb_frames": len(val_hashes),
            "exact_rgb_overlap_frames": len(train_hashes & val_hashes),
            "train_episodes": len(train_eps), "validation_episodes": len(val_eps)}


def collect(out: Path, episodes: int = 100, frames_per_episode: int = 100, seed: int = 61023,
            diverse_background: bool = False) -> dict:
    if episodes < 4 or episodes % 2:
        raise ValueError("episodes must be an even number of at least four")
    if frames_per_episode < 32:
        raise ValueError("frames_per_episode must be at least 32")

    specs = {spec.name: spec for spec in catalog()}
    engine = Engine()
    rng = np.random.default_rng(seed)
    # Use the complete engine inventory schema, not the sparse fixture starting inventory.
    from craftax.craftax_classic.envs.craftax_state import Inventory
    inventory_names = tuple(Inventory.__dataclass_fields__)
    achievement_count = 22
    rgb = np.empty((episodes, frames_per_episode, 63, 63, 3), dtype=np.uint8)
    actions = np.zeros((episodes, frames_per_episode), dtype=np.int16)
    rewards = np.zeros((episodes, frames_per_episode), dtype=np.float32)
    dones = np.zeros((episodes, frames_per_episode), dtype=bool)
    inventories = np.zeros((episodes, frames_per_episode, len(inventory_names)), dtype=np.int32)
    health = np.zeros((episodes, frames_per_episode), dtype=np.int32)
    achievements = np.zeros((episodes, frames_per_episode, achievement_count), dtype=bool)
    goal = np.empty(episodes, dtype=np.uint8)  # 0=wood, 1=stone
    event_frame = np.empty(episodes, dtype=np.int16)
    episode_seeds = np.empty(episodes, dtype=np.int32)
    paired_controls = bool(diverse_background)
    pair_ids = np.arange(episodes, dtype=np.int32) // 2 if paired_controls else np.arange(episodes, dtype=np.int32)
    control_action = np.zeros(episodes, dtype=np.uint8)  # paired counterfactual: DO then NOOP

    for ep in range(episodes):
        pair_id = ep // 2 if paired_controls else ep
        kind = pair_id % 2 if paired_controls else ep % 2
        name = "gather_wood" if kind == 0 else "gather_stone"
        spec = specs[name]
        world_seed = seed + pair_id * 7919 if paired_controls else seed + ep * 7919
        if paired_controls:
            event_at = 1
        else:
            event_at = int(rng.integers(10, min(35, frames_per_episode - 12)))
        control_action[ep] = 5 if not paired_controls or ep % 2 == 0 else 0
        state = engine.construct(spec, world_seed, context=1)
        if diverse_background:
            # Keep the controlled player/resource pair intact while changing
            # visible terrain outside the immediate interaction neighborhood.
            # The old fixture varied the seed but rewrote the whole map to one
            # fixed layout, leaving train/validation RGB frames duplicated.
            from craftax.craftax_classic.constants import BlockType as B
            bg_rng = np.random.default_rng(np.random.SeedSequence([world_seed, 9173]))
            terrain = np.asarray([B.GRASS.value, B.TREE.value, B.STONE.value,
                                  B.WATER.value, B.PATH.value, B.SAND.value], dtype=np.int32)
            grid = state.map
            for row in range(27, 38):
                for col in range(27, 38):
                    if 30 <= row <= 34 and 30 <= col <= 34:
                        continue
                    grid = grid.at[row, col].set(int(bg_rng.choice(terrain)))
            state = state.replace(map=grid)
        key = jax.random.PRNGKey(world_seed)
        goal[ep] = kind
        event_frame[ep] = event_at + 1  # observation after the gather action
        episode_seeds[ep] = world_seed

        for t in range(frames_per_episode):
            rgb[ep, t] = u8(engine.render(state))
            inventories[ep, t] = [int(getattr(state.inventory, field)) for field in inventory_names]
            health[ep, t] = int(state.player_health)
            achievements[ep, t] = np.asarray(state.achievements, dtype=bool)
            if t + 1 == frames_per_episode:
                break
            action = 5 if t == event_at and (not paired_controls or ep % 2 == 0) else 0
            key = jax.random.fold_in(key, t)
            obs, next_state, reward, done, _ = engine.step(key, state, action)
            if bool(done):
                raise RuntimeError(f"controlled episode {ep} terminated at frame {t + 1}; refusing invalid padding")
            actions[ep, t + 1] = action
            rewards[ep, t + 1] = float(reward)
            dones[ep, t + 1] = bool(done)
            state = next_state

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        frames=rgb,
        actions=actions,
        rewards=rewards,
        dones=dones,
        inventory=inventories,
        inventory_names=np.asarray(inventory_names),
        health=health,
        achievements=achievements,
        goal=goal,
        event_frame=event_frame,
        episode_seeds=episode_seeds,
        episode_ids=np.arange(episodes, dtype=np.int32),
        pair_ids=pair_ids,
        control_action=control_action,
    )
    item_wood = inventory_names.index("wood")
    item_stone = inventory_names.index("stone")
    wood_ok = sum(np.any(inventories[e, event_frame[e]:, item_wood] > inventories[e, :event_frame[e], item_wood].max()) for e in range(episodes) if goal[e] == 0)
    stone_ok = sum(np.any(inventories[e, event_frame[e]:, item_stone] > inventories[e, :event_frame[e], item_stone].max()) for e in range(episodes) if goal[e] == 1)
    report = {
        "path": str(out), "episodes": episodes, "frames": episodes * frames_per_episode,
        "frames_per_episode": frames_per_episode, "seed": seed,
        "wood_episodes": int(np.count_nonzero(goal == 0)), "stone_episodes": int(np.count_nonzero(goal == 1)),
        "wood_successful_collection_episodes": int(wood_ok), "stone_successful_collection_episodes": int(stone_ok),
        "inventory_fields": list(inventory_names), "achievement_flags": achievement_count,
        "event_frame_range": [int(event_frame.min()), int(event_frame.max())],
        "diverse_background": bool(diverse_background),
        "paired_same_tick_do_noop_controls": paired_controls,
        "episode_split_rgb_overlap": split_rgb_overlap(rgb, goal, seed=90210, groups=pair_ids),
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/labeled_goals.npz"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--frames-per-episode", type=int, default=100)
    parser.add_argument("--seed", type=int, default=61023)
    parser.add_argument("--diverse-background", action="store_true")
    args = parser.parse_args()
    print(json.dumps(collect(args.out, args.episodes, args.frames_per_episode, args.seed,
                             args.diverse_background), indent=2))


if __name__ == "__main__":
    main()
