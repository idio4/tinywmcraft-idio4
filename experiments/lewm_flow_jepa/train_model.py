"""Train one pinned upstream JEPA objective on episode-safe Craftax RGB windows."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data import episode_keys, split_episode_keys, split_fingerprint, window_indices

HERE = Path(__file__).resolve().parent
UPSTREAM = {
    "lewm": "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac",
    "flow_jepa": "6b6a88b45a93ba1bcb2ce65af6c2003e771fe376",
}


def save_resume_checkpoint(path, *, model, optimizer, next_epoch, metadata):
    """Atomically save all state needed to continue from the next epoch."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "next_epoch": int(next_epoch),
        "metadata": metadata,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def restore_resume_checkpoint(path, *, model, optimizer, expected_metadata):
    """Restore a resume checkpoint after validating model/split identity."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False)
    metadata = state.get("metadata", {})
    for key in ("model", "upstream_commit", "split_fingerprint", "config"):
        if metadata.get(key) != expected_metadata.get(key):
            raise ValueError(f"resume checkpoint {key} does not match this run")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    if torch.cuda.is_available() and state["rng"].get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    return int(state["next_epoch"])


def resume_location(value: str) -> str:
    """Keep remote ClearML URIs intact while normalizing local paths."""
    return value if "://" in value else str(Path(value))


def load_frames_mmap(path: Path) -> np.ndarray:
    """Inflate the large NPZ frame member once into an ignored mmap cache."""
    cache = path.with_suffix(path.suffix + ".frames.npy")
    member = "frames.npy"
    if cache.exists():
        return np.load(cache, mmap_mode="r", allow_pickle=False)
    with zipfile.ZipFile(path) as archive, archive.open(member) as source:
        version = np.lib.format.read_magic(source)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(source)
        else:
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(source)
        target = np.lib.format.open_memmap(
            cache, mode="w+", dtype=dtype, shape=shape, fortran_order=fortran_order
        )
        raw = target.view(np.uint8).reshape(-1)
        offset = 0
        while offset < raw.size:
            block = source.read(min(64 * 1024 * 1024, raw.size - offset))
            if not block:
                raise IOError(f"truncated frame array in {path}")
            raw[offset : offset + len(block)] = np.frombuffer(block, dtype=np.uint8)
            offset += len(block)
        target.flush()
    del target
    return np.load(cache, mmap_mode="r", allow_pickle=False)


def load_config(path: Path, smoke: bool) -> dict:
    cfg = json.loads(path.read_text())
    if smoke:
        cfg.update(epochs=1, steps_per_epoch=2, validation_batches=1, batch_size=4)
    return cfg


def import_upstream(model_name: str):
    folder = HERE / "vendor" / model_name
    sys.path.insert(0, str(folder))
    try:
        for module_name in ("module", "jepa"):
            sys.modules.pop(module_name, None)
        module = __import__("module")
        jepa = __import__("jepa")
        return module, jepa
    finally:
        sys.path.pop(0)


def build_model(model_name: str, cfg: dict):
    import torch
    from torch import nn

    upstream_module, upstream_jepa = import_upstream(model_name)

    class PixelEncoder(nn.Module):
        """Shared patch-transformer pixel encoder, initialized from scratch."""

        def __init__(self):
            super().__init__()
            width, patch = cfg["encoder_width"], cfg["patch_size"]
            grid = cfg["image_size"] // patch
            self.patch = nn.Conv2d(3, width, kernel_size=patch, stride=patch)
            self.cls = nn.Parameter(torch.zeros(1, 1, width))
            self.pos = nn.Parameter(torch.randn(1, grid * grid + 1, width) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=width,
                nhead=4,
                dim_feedforward=4 * width,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.transformer = nn.TransformerEncoder(layer, cfg["encoder_depth"])
            self.norm = nn.LayerNorm(width)

        def forward(self, pixels, interpolate_pos_encoding=True):
            del interpolate_pos_encoding
            x = self.patch(pixels / 255.0).flatten(2).transpose(1, 2)
            x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1)
            x = self.norm(self.transformer(x + self.pos))
            return SimpleNamespace(last_hidden_state=x)

    latent = cfg["latent_dim"]
    encoder_width = cfg["encoder_width"]
    action_encoder = upstream_module.Embedder(
        input_dim=cfg["action_count"], emb_dim=latent, smoothed_dim=latent
    )
    projector = upstream_module.MLP(
        input_dim=encoder_width, hidden_dim=2 * latent, output_dim=latent
    )
    common = dict(
        encoder=PixelEncoder(),
        action_encoder=action_encoder,
        projector=projector,
    )
    if model_name == "lewm":
        predictor = upstream_module.ARPredictor(
            num_frames=cfg["history_size"],
            depth=cfg["predictor_depth"],
            heads=cfg["predictor_heads"],
            mlp_dim=cfg["predictor_mlp_dim"],
            input_dim=latent,
            hidden_dim=latent,
            output_dim=latent,
            dim_head=cfg["predictor_dim_head"],
        )
        pred_proj = upstream_module.MLP(
            input_dim=latent, hidden_dim=2 * latent, output_dim=latent
        )
        return upstream_jepa.JEPA(**common, predictor=predictor, pred_proj=pred_proj)

    predictor = upstream_module.FlowTrajectoryPredictor(
        depth=cfg["predictor_depth"],
        heads=cfg["predictor_heads"],
        mlp_dim=cfg["predictor_mlp_dim"],
        input_dim=latent,
        hidden_dim=latent,
        action_dim=latent,
        output_dim=latent,
        output_proj_hidden_dim=2 * latent,
        causal_self_attention=True,
    )
    return upstream_jepa.JEPA(
        **common,
        predictor=predictor,
        num_flow_steps=8,
        flow_source="standard_noise",
    )


class WindowDataset:
    def __init__(self, path: Path, model_name: str, cfg: dict, split: str):
        self.archive = np.load(path, allow_pickle=False)
        self.model_name = model_name
        self.cfg = cfg
        self.split = split
        if f"{split}_windows" in self.archive.files:
            self.premade_frames = self.archive[f"{split}_windows"]
            self.premade_actions = self.archive[f"{split}_window_actions"]
            self.frames = self.premade_frames
            self.actions = self.premade_actions
            count = len(self.premade_frames)
            self.entries = [(i, 0) for i in range(count)]
            self.prewindowed = True
            self.keys = set(map(tuple, self.archive[f"{split}_episode_keys"]))
        else:
            self.frames = load_frames_mmap(path)
            self.actions = self.archive["actions"]
            ids = self.archive["episode_ids"]
            streams = self.archive["source_stream_ids"]
            keys = episode_keys(ids, streams)
            train_keys, val_keys = split_episode_keys(
                keys, cfg["validation_fraction"], cfg["split_seed"]
            )
            self.keys = train_keys if split == "train" else val_keys
            num_transitions = (
                cfg["history_size"]
                if model_name == "lewm"
                else cfg["history_size"] + cfg["planning_horizon"] - 1
            )
            self.entries = window_indices(
                ids,
                streams,
                self.archive["dones"],
                self.archive.get("truncated"),
                self.keys,
                num_transitions,
            )
            self.prewindowed = False
        if not self.entries:
            raise ValueError(f"no {split} windows available in {path}")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        stream_or_row, start = self.entries[idx]
        if self.prewindowed:
            frames = self.premade_frames[stream_or_row]
            actions = self.premade_actions[stream_or_row]
            frame_count = (
                self.cfg["history_size"] + 1
                if self.model_name == "lewm"
                else self.cfg["history_size"] + self.cfg["planning_horizon"]
            )
            frames = frames[:frame_count]
            actions = actions[: frame_count - 1]
        else:
            history = self.cfg["history_size"]
            ntrans = history if self.model_name == "lewm" else history + self.cfg["planning_horizon"] - 1
            frames = self.frames[start : start + ntrans + 1, stream_or_row]
            actions = self.actions[start : start + ntrans, stream_or_row]
        return np.asarray(frames), np.asarray(actions)


def batch_to_torch(items, cfg, model_name, device):
    import torch
    import torch.nn.functional as F

    if isinstance(items, (tuple, list)) and len(items) == 2 and hasattr(items[0], "shape"):
        frames, actions = items
        frames = frames.numpy() if hasattr(frames, "numpy") else frames
        actions = actions.numpy() if hasattr(actions, "numpy") else actions
    else:
        frames = np.stack([x[0] for x in items])
        actions = np.stack([x[1] for x in items])
    actions = np.asarray(actions, dtype=np.int64)
    pixels = torch.as_tensor(frames, device=device).permute(0, 1, 4, 2, 3).contiguous()
    action = F.one_hot(torch.as_tensor(actions, device=device), cfg["action_count"]).float()
    return {"pixels": pixels, "action": action}


def objective(model, sigreg, batch, model_name, cfg):
    out = model.encode(batch)
    emb, act_emb = out["emb"], out["act_emb"]
    h = cfg["history_size"]
    if model_name == "lewm":
        prediction = model.predict(emb[:, :h], act_emb[:, :h])
        target = emb[:, 1 : h + 1]
        pred_loss = (prediction - target).square().mean()
        sigreg_loss = sigreg(emb.transpose(0, 1))
    else:
        horizon = cfg["planning_horizon"]
        context = emb[:, :h]
        future_actions = act_emb[:, h - 1 : h - 1 + horizon]
        target = emb[:, h : h + horizon]
        pred_loss = model.flow_loss(context, future_actions, target)
        sigreg_input = emb.permute(1, 2, 0, 3).reshape(
            emb.size(1) * emb.size(2), emb.size(0), emb.size(3)
        )
        sigreg_loss = sigreg(sigreg_input)
    loss = pred_loss + cfg["sigreg_weight"] * sigreg_loss
    return loss, float(pred_loss.detach()), float(sigreg_loss.detach())


def train(args, task=None):
    import torch
    from torch.utils.data import DataLoader, Subset

    cfg = load_config(args.config, args.smoke)
    if args.model not in UPSTREAM:
        raise ValueError(args.model)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    require_cuda = args.require_cuda or (args.smoke and not args.allow_cpu)
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was required for this run, but torch.cuda.is_available() is false")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    print(
        json.dumps({"runtime_device": str(device), "gpu_name": gpu_name, "cuda_required": require_cuda}),
        flush=True,
    )

    data_path = str(args.data)
    if "://" in data_path:
        try:
            from clearml import StorageManager
        except ImportError as exc:
            raise RuntimeError("remote --data URIs require the ClearML StorageManager") from exc
        data_path = StorageManager.get_local_copy(
            remote_url=data_path,
            cache_context="craftax-jepa-smoke-v1",
        )
        if not data_path:
            raise RuntimeError(f"ClearML could not retrieve dataset URI: {args.data}")
    data_path = Path(data_path)
    train_data = WindowDataset(data_path, args.model, cfg, "train")
    val_data = WindowDataset(data_path, args.model, cfg, "val")
    train_ids = list(range(len(train_data)))
    # Validation archives preserve stream order. Permute once with a separate
    # deterministic RNG so a truncated validation pass doesn't inspect only
    # the earliest streams/episodes on every epoch.
    val_ids = np.random.default_rng(cfg["split_seed"] + 17_321).permutation(len(val_data)).tolist()
    if args.smoke:
        train_ids = train_ids[: min(len(train_ids), 32)]
        val_ids = val_ids[: min(len(val_ids), 8)]
    train_loader = DataLoader(
        Subset(train_data, train_ids), batch_size=cfg["batch_size"], shuffle=True, drop_last=False
    )
    val_loader = DataLoader(Subset(val_data, val_ids), batch_size=cfg["batch_size"], shuffle=False)

    model = build_model(args.model, cfg).to(device)
    module, _ = import_upstream(args.model)
    sigreg = module.SIGReg(knots=cfg["sigreg_knots"], num_proj=cfg["sigreg_num_proj"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    fingerprint = split_fingerprint(
        set(train_data.keys), set(val_data.keys)
    )
    outdir = args.out
    outdir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": args.model,
        "upstream_commit": UPSTREAM[args.model],
        "device": str(device),
        "gpu_name": gpu_name,
        "split_fingerprint": fingerprint,
        "config": cfg,
        "training_data": str(args.data),
        "objective": "MSE + SIGReg" if args.model == "lewm" else "flow matching + SIGReg",
        "note": "Shared scratch patch-transformer encoder; upstream JEPA predictor and objective modules.",
    }
    (outdir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")

    logger = None
    if task:
        task.connect(metadata)
        logger = task.get_logger()

    start_epoch = 0
    resume_path = args.resume
    if resume_path:
        resume_text = resume_location(str(resume_path))
        if "://" in resume_text:
            from clearml import StorageManager
            resume_text = StorageManager.get_local_copy(remote_url=resume_text)
            if not resume_text:
                raise RuntimeError(f"ClearML could not retrieve resume checkpoint: {resume_path}")
        start_epoch = restore_resume_checkpoint(
            Path(resume_text), model=model, optimizer=optimizer, expected_metadata=metadata
        )
        if start_epoch > cfg["epochs"]:
            raise ValueError("resume checkpoint epoch is beyond configured training epochs")
        print(json.dumps({"resumed_next_epoch": start_epoch, "checkpoint": str(resume_path)}), flush=True)

    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        train_metrics = []
        for step, items in enumerate(train_loader):
            if step >= cfg["steps_per_epoch"]:
                break
            batch = batch_to_torch(items, cfg, args.model, device)
            loss, pred, reg = objective(model, sigreg, batch, args.model, cfg)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_metrics.append((float(loss.detach()), pred, reg))

        model.eval()
        validation = []
        with torch.no_grad():
            for step, items in enumerate(val_loader):
                if step >= cfg["validation_batches"]:
                    break
                loss, pred, reg = objective(
                    model, sigreg, batch_to_torch(items, cfg, args.model, device), args.model, cfg
                )
                validation.append((float(loss), pred, reg))
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean([x[0] for x in train_metrics])),
            "train_pred_loss": float(np.mean([x[1] for x in train_metrics])),
            "train_sigreg": float(np.mean([x[2] for x in train_metrics])),
            "val_loss": float(np.mean([x[0] for x in validation])),
            "val_pred_loss": float(np.mean([x[1] for x in validation])),
            "val_sigreg": float(np.mean([x[2] for x in validation])),
        }
        print(json.dumps(record), flush=True)
        with (outdir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        if logger:
            for key, value in record.items():
                if key != "epoch":
                    logger.report_scalar("loss", key, value, iteration=epoch)

        # Epoch boundaries are durable restart points; this keeps the sampler position
        # unambiguous while preserving optimizer moments and all random streams.
        resume_ckpt = outdir / "resume.pt"
        save_resume_checkpoint(
            resume_ckpt, model=model, optimizer=optimizer, next_epoch=epoch + 1, metadata=metadata
        )
        if task and not task.upload_artifact(
            "resume", artifact_object=str(resume_ckpt), wait_on_upload=True
        ):
            raise RuntimeError("ClearML failed to persist the resumable checkpoint")

    ckpt = outdir / f"{args.model}.pt"
    torch.save({"model": model.state_dict(), "metadata": metadata}, ckpt)
    if task:
        for name, obj in (
            ("checkpoint", str(ckpt)),
            ("config", metadata),
            ("metrics", str(outdir / "metrics.jsonl")),
        ):
            if not task.upload_artifact(name, artifact_object=obj, wait_on_upload=True):
                raise RuntimeError(f"ClearML failed to upload {name}")
        task.close()
    return ckpt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(UPSTREAM), required=True)
    parser.add_argument("--data", default="data/train.npz")
    parser.add_argument("--config", type=Path, default=HERE / "shared_config.json")
    parser.add_argument("--out", type=Path, default=Path("runs/lewm_flow_jepa"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--clearml", action="store_true")
    parser.add_argument("--resume", help="local path or ClearML storage URI to a resume.pt checkpoint")
    task = None
    if "--clearml" in sys.argv or os.environ.get("CLEARML_TASK_ID"):
        try:
            from clearml import Task
        except ImportError as exc:
            raise RuntimeError("--clearml requires the ClearML Python package") from exc
        task = Task.init(
            project_name="Craftax JEPA",
            task_name="craftax-jepa-training",
            reuse_last_task_id=bool(os.environ.get("CLEARML_TASK_ID")),
            auto_connect_frameworks=False,
            auto_connect_arg_parser=True,
        )
    args = parser.parse_args()
    print(train(args, task=task), flush=True)


if __name__ == "__main__":
    main()
