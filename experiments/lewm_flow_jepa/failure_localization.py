"""Frozen first-step diagnostics. Run from repository root with --smoke first."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from planning_eval import Action, HERE, ROOT, inventory_goal_index, load_adapter
from goal_heads import batch_encode

RUNS = ROOT / "runs"
A = RUNS / "counterfactual-full"
B = RUNS / "interaction-full"
ACTIONS = np.zeros((17, 8), dtype=np.int64)
ACTIONS[:, 0] = np.arange(17)
DO = Action.DO.value
assert DO == 5 and Action.NOOP.value == 0


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_probe(x, y):
    """Balanced linear possession probe on real B training embeddings only."""
    torch.manual_seed(3072)
    y = torch.tensor(y, dtype=torch.float32)
    assert 0 < y.sum() < len(y)
    mean, std = x.mean(0), x.std(0).clamp_min(1e-5)
    layer = torch.nn.Linear(x.size(-1), 1)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=.01)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=(1-y).sum()/y.sum())
    features = (x - mean) / std
    for _ in range(200):
        optimizer.zero_grad()
        loss(layer(features).flatten(), y).backward()
        optimizer.step()
    layer.requires_grad_(False)
    return lambda z: layer((z - mean) / std).squeeze(-1)


def checkpoints(model):
    return {"original": A / "source_models" / f"{model}.pt",
            "A_control": A / "counterfactual_only" / model / f"{model}.pt",
            "A_aux": A / "auxiliary" / model / f"{model}.pt",
            "B_control": B / "native_only" / model / f"{model}.pt",
            "B_aux": B / "interaction" / model / f"{model}.pt"}


def evaluate(data, model, smoke):
    head = RUNS / "repair-paired" / f"{model}_goal_head.pt"
    assert torch.load(head, map_location="cpu", weights_only=False)["target_names"] == [
        "wood_present", "stone_present"]
    samples = 4 if model == "flow_jepa" else 1
    rows = []
    for version, path in checkpoints(model).items():
        adapter = load_adapter(model, str(path), str(head), HERE / "shared_config.json",
                               torch.device("cpu"))
        if samples > 1:
            assert adapter.model.num_flow_steps == 8
        frozen = {k: v for k, v in adapter.model.state_dict().items()
                  if k.split('.')[0] not in ('action_encoder', 'predictor', 'pred_proj')}
        if version == "original":
            reference = frozen
            # One current observation and all 17 real immediate outcomes per state.
            frames = np.stack([np.concatenate((c[-1:], f[:, 0]))
                               for _, _, _, _, _, c, f, _, _ in data])
            real = batch_encode(adapter.model, frames, torch.device("cpu"))
            probes = {}
            for goal in ("wood", "stone"):
                ids = [i for i, d in enumerate(data) if d[0] == "train" and d[2] == goal]
                y = np.stack([np.asarray(data[i][-1]) > 0 for i in ids])
                probes[goal] = fit_probe(real[ids, 1:].flatten(0, 1), y.flatten())
        assert frozen.keys() == reference.keys()
        assert all(torch.equal(v, reference[k]) for k, v in frozen.items())
        print(model, version, flush=True)
        for i, (split, seed, goal, condition, facing, ctx, future, before, after) in enumerate(data):
            if split == "train":
                continue
            assert before == 0
            idx = inventory_goal_index(goal)
            z = real[i]
            pred = adapter.predict(ctx, [0, 0], ACTIONS, samples, int(seed))[:, :, 0]
            err = (pred - z[1:, None]).norm(dim=-1).mean(1)
            effect_err = ((pred - pred[:1]) - (z[1:] - z[1])[..., None, :]).norm(dim=-1).mean(1)
            for name, score in (("head", lambda x: adapter.goal_head(x)[..., idx]),
                                ("linear", probes[goal])):
                observed = score(z).sigmoid()
                draws = score(pred).sigmoid()
                imagined = draws.mean(dim=1)
                if smoke and name == "head":
                    np.testing.assert_allclose(imagined.numpy(), adapter.score(
                        ctx, [0, 0], ACTIONS, idx, samples, int(seed), "first"), atol=1e-6)
                    for a in (0, DO):
                        np.testing.assert_allclose(float(observed[a+1]),
                            adapter.score_observation(future[a, 0], idx), atol=1e-5)
                for a in range(17):
                    rows.append(dict(split=split, model=model, checkpoint=version,
                        readout=name, goal=goal, condition=condition, seed=int(seed),
                        state_id=f"{split}-{seed}-{condition}",
                        pair_id="" if split == "A" else f"{split}-{seed}",
                        facing=int(facing), action=a, action_name=Action(a).name,
                        before=int(before), after=int(after[a]), gain=int(after[a]-before),
                        current=float(observed[0]), real=float(observed[a+1]),
                        real_noop=float(observed[1]), real_margin=float(observed[a+1]-observed[1]),
                        imagined=float(imagined[a]), imagined_noop=float(imagined[0]),
                        imagined_margin=float(imagined[a]-imagined[0]),
                        samples=json.dumps(draws[a].tolist()), latent_l2=float(err[a]),
                        effect_l2=float(effect_err[a])))
    return rows


def summarize(rows, out):
    groups = defaultdict(list)
    keys = ("split", "model", "checkpoint", "readout", "goal")
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    metrics, paired, actions = [], [], []
    for key, group in groups.items():
        labels = dict(zip(keys, key))
        scenes = {}
        for condition in ("valid", "invalid"):
            selected = [r for r in group if r["condition"] == condition]
            n = len(selected)//17
            assert n and all(r["action"] == i % 17 for i, r in enumerate(selected))
            def array(k):
                return np.array([r[k] for r in selected]).reshape(n, 17)
            y = array("gain") > 0
            valid = condition == "valid"
            assert np.all(y.sum(1) == int(valid)) and np.all(y[:, DO] == valid)
            scenes[condition] = {r["seed"]: r for r in selected if r["action"] == DO}
            for channel in ("real", "imagined"):
                x = array(channel)
                pos = x >= .5
                margin = x[:, DO] - x[:, 0]
                diff = x[:, DO, None] - np.delete(x, DO, axis=1)
                metrics.append(dict(**labels, condition=condition, channel=channel, scenes=n,
                    accuracy=(pos == y).mean(), sensitivity=pos[y].mean() if valid else "",
                    specificity=(~pos[~y]).mean(), tp=int(pos[y].sum()), fp=int(pos[~y].sum()),
                    negatives=int((~y).sum()), any_fp=int((pos & ~y).any(1).sum()),
                    scene_fpr=(pos & ~y).any(1).mean() if not valid else "",
                    top_wins=int((diff.min(1)>0).sum()) if valid else "",
                    top_ties=int((diff.min(1)==0).sum()) if valid else "",
                    pair_wins=int((diff>0).sum()) if valid else "",
                    pair_ties=int((diff==0).sum()) if valid else "",
                    pair_accuracy=((diff>0)+.5*(diff==0)).mean() if valid else "",
                    do_wins=int((margin>0).sum()), do_ties=int((margin==0).sum()),
                    mean_margin=margin.mean()))
            for a in range(17):
                values = selected[a::17]
                actions.append(dict(**labels, condition=condition, action=Action(a).name, n=n,
                    real_positive_rate=np.mean([r["real"]>=.5 for r in values]),
                    imagined_positive_rate=np.mean([r["imagined"]>=.5 for r in values]),
                    latent_l2=np.mean([r["latent_l2"] for r in values]),
                    effect_l2=np.mean([r["effect_l2"] for r in values])))
        if labels["split"] != "A":
            assert scenes["valid"].keys() == scenes["invalid"].keys()
            for field in ("real", "imagined", "real_margin", "imagined_margin"):
                d = np.array([v[field]-scenes["invalid"][s][field]
                              for s, v in scenes["valid"].items()])
                paired.append(dict(**labels, field=field, pairs=len(d), higher=int((d>0).sum()),
                                   tied=int((d==0).sum()), mean_difference=d.mean()))
    write(out/"metrics.csv", metrics)
    write(out/"paired.csv", paired)
    write(out/"by_action.csv", actions)


if __name__ == "__main__":
    from localization_data import prepare
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=RUNS/"failure-localization")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = args.out / ("smoke" if args.smoke else "full")
    out.mkdir(parents=True, exist_ok=False)
    data = list(prepare(out, args.smoke))
    rows = []
    for model in ("lewm", "flow_jepa"):
        rows.extend(evaluate(data, model, args.smoke))
    assert np.isfinite([[r[k] for k in ("real","imagined","latent_l2","effect_l2")] for r in rows]).all()
    write(out/"outcomes.csv", rows)
    summarize(rows, out)
    print("Completed", len(rows), "readout rows at", out)
