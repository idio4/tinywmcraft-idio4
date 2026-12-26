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
import json
import sys
from pathlib import Path

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from mechanics_eval.scenarios import Engine, catalog, u8


def collect(out: Path, episodes: int = 100, frames_per_episode: int = 100, seed: int = 61023) -> dict:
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

    for ep in range(episodes):
        kind = ep % 2
        name = "gather_wood" if kind == 0 else "gather_stone"
        spec = specs[name]
        world_seed = seed + ep * 7919
        event_at = int(rng.integers(10, min(35, frames_per_episode - 12)))
        state = engine.construct(spec, world_seed, context=1)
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
            action = 5 if t == event_at else 0  # exactly one controlled gather intervention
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
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/labeled_goals.npz"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--frames-per-episode", type=int, default=100)
    parser.add_argument("--seed", type=int, default=61023)
    args = parser.parse_args()
    print(json.dumps(collect(args.out, args.episodes, args.frames_per_episode, args.seed), indent=2))


if __name__ == "__main__":
    main()
