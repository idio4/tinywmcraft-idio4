"""Compare real and imagined scores for DO/NOOP against every first action."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechanics_eval.scenarios import Engine, catalog, u8
from planning_eval import load_adapter, inventory_goal_index
from craftax.craftax_classic.constants import Action, BlockType as B


def randomize_background(state, seed):
    rng = np.random.default_rng(seed)
    terrain = np.asarray([B.GRASS.value, B.TREE.value, B.STONE.value,
                          B.WATER.value, B.PATH.value, B.SAND.value])
    grid = state.map
    for row in range(27, 38):
        for col in range(27, 38):
            if 30 <= row <= 34 and 30 <= col <= 34:
                continue
            grid = grid.at[row, col].set(int(rng.choice(terrain)))
    return state.replace(map=grid)


def run(checkpoints, heads, output: Path, count=20, require_cuda=False):
    import jax
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA required for first-action probe")
    config = HERE / "shared_config.json"
    adapters = {name: load_adapter(name, checkpoints[name], heads[name], config, device)
                for name in checkpoints}
    engine, specs = Engine(), {s.name: s for s in catalog()}
    rows = []
    cases = (("wood", "gather_wood", "success"), ("wood", "gather_empty", "failed"),
             ("stone", "gather_stone", "success"), ("stone", "gather_stone_no_tool", "failed"))
    actions = np.arange(17, dtype=np.int64)
    sequences = np.zeros((len(actions), adapters["lewm"].cfg["planning_horizon"]), np.int64)
    sequences[:, 0] = actions
    for goal, scenario, outcome in cases:
        for i in range(count):
            seed = 92_000_000 + i
            state = randomize_background(engine.construct(specs[scenario], seed, context=2), seed)
            frame0 = u8(engine.render(state))
            key = jax.random.fold_in(jax.random.PRNGKey(seed), 0)
            _, base, _, _, _ = engine.step(key, state, int(Action.NOOP.value))
            frame1 = u8(engine.render(base))
            frames, delta = [], []
            common = jax.random.fold_in(jax.random.PRNGKey(seed), 1)
            before = int(getattr(base.inventory, goal))
            for action in actions:
                _, nxt, _, _, _ = engine.step(common, base, int(action))
                frames.append(u8(engine.render(nxt)))
                delta.append(int(getattr(nxt.inventory, goal)) - before)
            history = np.stack((frame0, frame1))
            for name, adapter in adapters.items():
                goal_index = inventory_goal_index(goal)
                predicted = adapter.predict(history, [0, 0], sequences, num_samples=4, sample_seed=seed)
                with torch.no_grad():
                    logits = adapter.goal_head(predicted.reshape(-1, predicted.shape[-1]))[:, goal_index]
                    probs = torch.sigmoid(logits).reshape(len(actions), 4, adapter.cfg["planning_horizon"])
                    first = probs[:, :, 0].mean(dim=1).cpu().numpy()
                    mean = probs.mean(dim=(1, 2)).cpu().numpy()
                real = np.asarray([adapter.score_observation(frame, goal_index) for frame in frames])
                for action in actions:
                    others = np.delete(actions, action)
                    rows.append({"goal": goal, "outcome": outcome, "seed": seed, "model": name,
                                 "action": int(action), "action_name": Action(int(action)).name,
                                 "actual_inventory_delta": int(delta[action]),
                                 "real_next_frame_score": float(real[action]),
                                 "imagined_first_step_score": float(first[action]),
                                 "imagined_horizon_mean_score": float(mean[action]),
                                 "do_top1_real": bool(real[5] > np.max(np.delete(real, 5))),
                                 "do_top1_predicted_first": bool(first[5] > np.max(np.delete(first, 5))),
                                 "do_top1_predicted_mean": bool(mean[5] > np.max(np.delete(mean, 5)))})
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {}
    for name in adapters:
        summary[name] = {}
        for outcome in ("success", "failed"):
            selection = [r for r in rows if r["model"] == name and r["outcome"] == outcome and r["action"] == 5]
            summary[name][outcome] = {
                "actual_do_collection_rate": float(np.mean([r["actual_inventory_delta"] > 0 for r in selection])),
                "real_do_strict_top1_rate": float(np.mean([r["do_top1_real"] for r in selection])),
                "imagined_first_step_do_strict_top1_rate": float(np.mean([r["do_top1_predicted_first"] for r in selection])),
                "imagined_mean_do_strict_top1_rate": float(np.mean([r["do_top1_predicted_mean"] for r in selection])),
                "mean_real_do_score": float(np.mean([r["real_next_frame_score"] for r in selection])),
                "mean_real_noop_score": float(np.mean([r["real_next_frame_score"] for r in rows if r["model"] == name and r["outcome"] == outcome and r["action"] == 0])),
                "mean_imagined_first_do_score": float(np.mean([r["imagined_first_step_score"] for r in selection])),
                "mean_imagined_first_noop_score": float(np.mean([r["imagined_first_step_score"] for r in rows if r["model"] == name and r["outcome"] == outcome and r["action"] == 0])),
                "mean_imagined_horizon_do_score": float(np.mean([r["imagined_horizon_mean_score"] for r in selection])),
                "mean_imagined_horizon_noop_score": float(np.mean([r["imagined_horizon_mean_score"] for r in rows if r["model"] == name and r["outcome"] == outcome and r["action"] == 0])),
            }
    summary["csv"] = str(csv_path)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lewm-checkpoint", required=True)
    p.add_argument("--flow-jepa-checkpoint", required=True)
    p.add_argument("--lewm-head", required=True)
    p.add_argument("--flow-jepa-head", required=True)
    p.add_argument("--out", type=Path, default=Path("runs/repair-paired/first-action-probe"))
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--require-cuda", action="store_true")
    a = p.parse_args()
    ck = {"lewm": a.lewm_checkpoint, "flow_jepa": a.flow_jepa_checkpoint}
    hd = {"lewm": a.lewm_head, "flow_jepa": a.flow_jepa_head}
    print(json.dumps(run(ck, hd, a.out, a.count, a.require_cuda), indent=2))


if __name__ == "__main__":
    main()
