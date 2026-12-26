"""Read-only structural audit for the TinyWMCraft NPZ datasets."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np


LABEL_HINTS = ("inventory", "achievement", "state", "episode", "seed", "goal")


def npy_header(stream) -> tuple[tuple[int, ...], bool, str]:
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version in {(2, 0), (3, 0)}:
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"unsupported NPY header version: {version}")
    return shape, fortran_order, str(dtype)


def inspect(path: Path) -> dict:
    # Read NPY headers directly from the ZIP. In particular, never inflate the multi-GB frames array.
    with zipfile.ZipFile(path) as zf:
        headers = {}
        for member in zf.namelist():
            if member.endswith(".npy"):
                with zf.open(member) as stream:
                    shape, _, dtype = npy_header(stream)
                headers[member[:-4]] = {"shape": list(shape), "dtype": dtype}
        summary = {
            "path": str(path),
            "file_bytes": path.stat().st_size,
            "arrays": headers,
        }
        # Metadata and episode/action vectors are small; pixel arrays are deliberately excluded.
        with np.load(path, allow_pickle=False) as archive:
            names = archive.files
            meta = archive["meta"] if "meta" in names else None
            if meta is not None:
                try:
                    summary["meta"] = json.loads(str(meta.item()))
                except (ValueError, TypeError, json.JSONDecodeError):
                    summary["meta"] = str(meta)[:1000]
            small = {
                name: archive[name]
                for name in names
                if name != "frames" and archive[name].nbytes <= 64 * 1024 * 1024
            }
        frames, actions = headers.get("frames"), small.get("actions")
        if frames is not None and actions is not None:
            fshape = tuple(frames["shape"])
            ashape = actions.shape
            frame_prefix = fshape[:-3]
            if frame_prefix == ashape:
                alignment = "same-length per-item sequences; inspect split metadata for clip semantics"
            elif (
                len(frame_prefix) == len(ashape)
                and frame_prefix[0] == ashape[0] + 1
                and frame_prefix[1:] == ashape[1:]
            ):
                alignment = "actions[t] transition frames[t] -> frames[t+1]; extra final-time frame is next observation"
            else:
                alignment = "unresolved frame/action shape mismatch"
            summary["frame_action_alignment"] = {
                "frames_shape": list(fshape),
                "actions_shape": list(ashape),
                "semantics": alignment,
            }
        else:
            summary["frame_action_alignment"] = "missing frames or actions"

        summary["label_candidates"] = [
            name for name in headers if any(hint in name.lower() for hint in LABEL_HINTS)
        ]
        summary["episode_boundary_candidates"] = {}
        for name in ("dones", "truncated"):
            value = small.get(name)
            if value is not None:
                summary["episode_boundary_candidates"][name] = {
                    "shape": list(value.shape),
                    "positive_count": int(np.count_nonzero(value)),
                    "has_any_boundary": bool(np.any(value)),
                }
        summary["episode_identity_available"] = any(
            name.lower() in {"episode_id", "episode_ids", "trajectory_id", "trajectory_ids"}
            for name in headers
        )
        summary["split_leakage_auditable_from_archive"] = bool(
            summary["episode_identity_available"]
        )
        if "event_names" in small:
            summary["event_names"] = [str(x) for x in small["event_names"].tolist()]
        return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    paths = args.paths or [Path("data/train.npz"), Path("data/eval.npz")]
    reports = []
    for path in paths:
        if path.is_file():
            reports.append(inspect(path))
        else:
            reports.append({"path": str(path), "missing": True})
    print(json.dumps(reports, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
