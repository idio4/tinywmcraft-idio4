"""Episode-level splitting and boundary-safe window indexing."""

from __future__ import annotations

import hashlib

import numpy as np

EpisodeKey = tuple[int, int]  # (source stream id, episode id)


def episode_keys(episode_ids: np.ndarray, source_stream_ids: np.ndarray) -> list[EpisodeKey]:
    ids = np.asarray(episode_ids)
    streams = np.asarray(source_stream_ids).reshape(-1)
    if ids.ndim != 2 or ids.shape[1] != len(streams):
        raise ValueError("episode_ids must have shape (time, streams) matching source_stream_ids")
    return sorted({(int(streams[e]), int(ids[t, e])) for t in range(ids.shape[0]) for e in range(ids.shape[1])})


def split_episode_keys(
    keys: list[EpisodeKey], validation_fraction: float = 0.2, seed: int = 0
) -> tuple[set[EpisodeKey], set[EpisodeKey]]:
    """Deterministically split whole (stream, episode) groups, independent of input order."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    ordered = sorted(set(keys))
    if len(ordered) < 2:
        raise ValueError("at least two distinct episodes are required")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ordered))
    n_val = min(len(ordered) - 1, max(1, round(len(ordered) * validation_fraction)))
    validation = {ordered[int(i)] for i in order[:n_val]}
    train = set(ordered) - validation
    return train, validation


def window_indices(
    episode_ids: np.ndarray,
    source_stream_ids: np.ndarray,
    dones: np.ndarray,
    truncated: np.ndarray | None,
    allowed_episodes: set[EpisodeKey],
    transitions: int,
) -> list[tuple[int, int]]:
    """Return (stream_column, start_t) windows that never cross an episode boundary.

    A window contains `transitions` action transitions and their `transitions + 1`
    observations. Any done/truncated action is excluded because its next frame is a reset.
    """
    ids = np.asarray(episode_ids)
    done = np.asarray(dones, dtype=bool)
    trunc = np.zeros_like(done) if truncated is None else np.asarray(truncated, dtype=bool)
    streams = np.asarray(source_stream_ids).reshape(-1)
    if ids.ndim != 2 or ids.shape != done.shape or ids.shape != trunc.shape:
        raise ValueError("episode_ids, dones and truncated must share shape (time, streams)")
    if ids.shape[1] != len(streams) or transitions < 1:
        raise ValueError("stream count mismatch or transitions must be positive")
    result = []
    for e, stream in enumerate(streams):
        for start in range(ids.shape[0] - transitions + 1):
            key = (int(stream), int(ids[start, e]))
            end = start + transitions
            if key not in allowed_episodes:
                continue
            if not np.all(ids[start:end, e] == ids[start, e]):
                continue
            if np.any(done[start:end, e] | trunc[start:end, e]):
                continue
            result.append((e, start))
    return result


def split_fingerprint(train: set[EpisodeKey], validation: set[EpisodeKey]) -> str:
    """Stable provenance digest for storing the exact episode partition with checkpoints."""
    if train & validation:
        raise ValueError("train and validation episodes overlap")
    body = "train=" + repr(sorted(train)) + "\nvalidation=" + repr(sorted(validation)) + "\n"
    return hashlib.sha256(body.encode()).hexdigest()
