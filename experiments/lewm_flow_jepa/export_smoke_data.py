"""Export a tiny private artifact of valid windows for cluster smoke training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data import episode_keys, split_episode_keys, split_fingerprint, window_indices
from train_model import load_frames_mmap


def export(source: Path, out: Path, windows_per_split: int = 16, seed: int = 3072) -> dict:
    with np.load(source, allow_pickle=False) as archive:
        frames_source = load_frames_mmap(source)
        ids = archive["episode_ids"]
        streams = archive["source_stream_ids"]
        all_keys = episode_keys(ids, streams)
        train_keys, val_keys = split_episode_keys(all_keys, 0.2, seed=0)
        indices = {}
        for split, allowed in (("train", train_keys), ("val", val_keys)):
            candidates = window_indices(
                ids, streams, archive["dones"], archive["truncated"], allowed, transitions=9
            )
            rng = np.random.default_rng(seed + (0 if split == "train" else 1))
            rng.shuffle(candidates)
            chosen, used = [], set()
            for stream, start in candidates:
                key = (int(streams[stream]), int(ids[start, stream]))
                if key in used:
                    continue
                chosen.append((stream, start, key))
                used.add(key)
                if len(chosen) >= windows_per_split:
                    break
            if len(chosen) < 2:
                raise ValueError(f"not enough distinct {split} episode windows")
            frames = np.stack(
                [frames_source[start : start + 10, stream] for stream, start, _ in chosen]
            )
            actions = np.stack(
                [archive["actions"][start : start + 9, stream] for stream, start, _ in chosen]
            )
            indices[split] = (frames, actions, np.asarray([key for _, _, key in chosen], np.int64))
    out.parent.mkdir(parents=True, exist_ok=True)
    values = {}
    for split, (frames, actions, keys) in indices.items():
        values[f"{split}_windows"] = frames
        values[f"{split}_window_actions"] = actions
        values[f"{split}_episode_keys"] = keys
    np.savez_compressed(out, **values)
    train_ep = set(map(tuple, indices["train"][2]))
    val_ep = set(map(tuple, indices["val"][2]))
    if train_ep & val_ep:
        raise AssertionError("smoke train and validation episodes overlap")
    report = {
        "source": str(source),
        "output": str(out),
        "frames_per_window": 10,
        "transitions_per_window": 9,
        "train_windows": len(indices["train"][0]),
        "validation_windows": len(indices["val"][0]),
        "train_episode_keys": sorted([[int(x) for x in key] for key in train_ep]),
        "validation_episode_keys": sorted([[int(x) for x in key] for key in val_ep]),
        "split_fingerprint": split_fingerprint(train_ep, val_ep),
        "boundary_actions_included": False,
        "source_world_model_archives_modified": False,
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("data/train.npz"))
    parser.add_argument("--out", type=Path, default=Path("data/jepa_smoke_windows.npz"))
    parser.add_argument("--windows-per-split", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.out, args.windows_per_split), indent=2))


if __name__ == "__main__":
    main()
