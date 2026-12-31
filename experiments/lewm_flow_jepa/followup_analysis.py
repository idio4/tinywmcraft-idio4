"""Fit frozen-feature probes and save sample-level records for the five tests."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from failure_localization import B, DO, HERE, RUNS, batch_encode, checkpoints, load_adapter, write

CFG = json.loads((HERE / 'followup_config.json').read_text())
SPLITS = ('train', 'val', 'test')
VERSIONS = list(checkpoints('lewm'))


def effect(x):
    return x[:, :, DO] - x[:, :, 0]


def interaction(x):
    return x[:, 0] - x[:, 1]


def primary(real, pred):
    energy = real.square().sum(-1)
    return energy, energy - (pred-real).square().sum(-1)


def labels(x):
    y = torch.zeros(x.shape[:-1])
    if y.ndim == 4:
        y[:, 0, DO] = 1
    else:
        y[:, 0] = 1
    return y


def fit(x, seed, mlp=False, y=None):
    torch.manual_seed(seed)
    y = (labels(x) if y is None else y).flatten()
    x = x.reshape(-1, 128)
    mean, sd = x.mean(0), x.std(0)
    features = (x-mean)/sd.clamp_min(1e-5)
    net = (nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
           if mlp else nn.Linear(128, 1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=CFG['lr'])
    loss = nn.BCEWithLogitsLoss(pos_weight=(1-y).sum()/y.sum())
    for _ in range(CFG['epochs']):
        optimizer.zero_grad()
        loss(net(features).flatten(), y).backward()
        optimizer.step()
    return net.requires_grad_(False).eval(), mean, sd, features.abs().max()


def scores(probe, x):
    net, mean, sd, train_max = probe
    f = (x-mean)/sd.clamp_min(1e-5)
    logits = net(f.float()).squeeze(-1)
    features = net[:-1](f) if isinstance(net, nn.Sequential) else f
    last = net[-1] if isinstance(net, nn.Sequential) else net
    high = nn.functional.linear(features.double(), last.weight.double(), last.bias.double()).squeeze(-1)
    assert torch.isfinite(logits).all() and torch.isfinite(high).all()
    return dict(logit=logits, prob=logits.sigmoid(), logit64=high, prob64=high.sigmoid(),
                train_max=train_max, test_max=f.abs().max(), sd_min=sd.min(), floored=(sd<1e-5).sum())


def threshold(p):
    # All branches have the same number of draws, including the validation DO pairs.
    p = p.mean(-1)
    if p.ndim == 3:
        p = p[:, :, DO]
    options = torch.unique(torch.cat([p.flatten(), torch.tensor([.5])]))
    acc = ((p[None] >= options[:, None, None]) == torch.tensor([True, False])).float().mean((1,2))
    choices = options[acc == acc.max()]
    return choices[(choices-.5).abs().argmin()], acc.max()


def aligned(x, z):
    return z[:, :, :1].double() + (x.double()-x[:, :, :1].double())


def fixed_control(xs):
    delta = (xs[0]-xs[0][:, :, :1]).double().mean((0,1,3), keepdim=True)
    fixed = [(x[:, :, :1].double()+delta).float() for x in xs]
    for x in fixed:
        assert interaction(effect(x)).abs().max() < 1e-6
    return fixed


def save(path, **items):
    np.savez_compressed(path, **{k: np.asarray(v) for k,v in items.items()})


def analyze(root, goal, model, smoke, include_mlp=True):
    out = root/'records'/model/goal
    out.mkdir(parents=True, exist_ok=True)
    def get(split, version):
        x = torch.from_numpy(np.load(root/f'{goal}_{split}_{model}_{version}.npy'))
        assert torch.isfinite(x).all()
        return x
    def series(v):
        return [get(s,v) for s in SPLITS]
    real = series('real')
    current = [x.unsqueeze(2) for x in series('current')]
    adapter = load_adapter(model, checkpoints(model)['original'],
                           RUNS/'repair-paired'/f'{model}_goal_head.pt',
                           HERE/'shared_config.json', torch.device('cpu'))
    z = get('cue','real')
    save(out/'cue_head.npz', prob=adapter.goal_head(z)[..., int(goal=='stone')].sigmoid())
    # Historical B training examples were encoded in batches of 18 frames per scene.
    with np.load(B/'train_matched_pairs.npz') as data:
        contexts = data['contexts'].reshape(-1,2,63,63,3)
        frames = data['branch_frames'].reshape(-1,17,8,63,63,3)
        rgb = np.concatenate((contexts[:, -1:], frames[:,:,0]), axis=1)
        old_x = batch_encode(adapter.model,rgb,torch.device('cpu'))[:,1:].reshape(2,20,2,17,1,128)
        old_y = data['inventory_increase'].reshape(2,20,2,17,2)
    g = int(goal=='stone')
    assert np.array_equal(old_y[g,...,g],labels(old_x[g]).squeeze(-1).numpy())
    historical = fit(old_x[g],3072)
    def apply(tag, probe, val, test, **extra):
        validation = scores(probe,val)['prob']
        t, ba = threshold(validation)
        r = scores(probe,test)
        save(out/f'{tag}.npz', **r, threshold=t, val_ba=ba, validation=validation, **extra)
        return float(ba)
    seeds = CFG['seeds'][:1] if smoke else CFG['seeds']
    shared = {(kind, seed): fit(values[0],seed,kind=='mlp')
              for seed in seeds for kind,values in [('linear',real), ('mlp',real),
                                                     ('effect',list(map(effect,real)))]}
    for seed in seeds:
        apply(f'current_{seed}',fit(current[0],seed),*current[1:])
        save(out/f'cue_{seed}.npz',**scores(shared['linear',seed],z))
    save(out/'historical_real.npz', **scores(historical,get('old','real')))
    for version in VERSIONS:
        print(model,goal,version,flush=True)
        old = get('old',version)
        save(out/f'old_{version}.npz',**scores(historical,old))
        pred = series(version)
        x = pred[-1]
        assert x.shape[3] == CFG['draws'][model]
        if model == 'flow_jepa':
            extra = get('extra',version)
            torch.testing.assert_close(extra[:,:,:,:4], x[:len(extra)], atol=1e-5, rtol=1e-5)
        fixed = fixed_control(pred)
        for seed in seeds:
            p = shared['linear',seed]
            if model == 'flow_jepa':
                apply(f'{version}_extra_{seed}',p,real[1],extra)
            native = scores(p,x)['logit64']
            shifted = scores(p,aligned(x,real[2]))['logit64']
            # Standardize both in double to check the affine invariant before rounding.
            raw64 = scores(p,x.double())['logit64']
            diff = (shifted-shifted[:,:,:1])-(raw64-raw64[:,:,:1])
            assert diff.abs().max()<1e-8
            order = lambda v: (v.mean(-1).unsqueeze(-1) - v.mean(-1).unsqueeze(-2))
            assert ((order(shifted).sign() == order(raw64).sign()) |
                    (order(raw64).abs() <= 1e-8)).all()
            apply(f'{version}_shift_{seed}',p,real[1],aligned(x,real[2]),
                  invariant=diff.abs().max(), rounding=(native-raw64).abs().max())
            for kind,domains in [('linear',dict(R=real,I=pred,F=fixed)),
                                 ('effect',dict(R=list(map(effect,real)),I=list(map(effect,pred)))),
                                 ('mlp',dict(R=real,I=pred,F=fixed))]:
                if kind=='mlp' and (not include_mlp or version.startswith('A')):
                    continue
                for source, values in domains.items():
                    probe = shared[kind,seed] if source=='R' else fit(values[0],seed,kind=='mlp')
                    for target, targets in domains.items():
                        if (source=='F') != (target=='F'):
                            continue
                        apply(f'{version}_{kind}_{source}{target}_{seed}',probe,values[1],targets[2])
    print('done',out,flush=True)


def validation_trigger(root):
    rows = []
    for model in ('lewm','flow_jepa'):
        for goal in ('wood','stone'):
            for version in VERSIONS:
                x,val = [torch.from_numpy(np.load(root/f'{goal}_{split}_{model}_{version}.npy'))
                         for split in ('train','val')]
                for seed in CFG['seeds']:
                    t,ba = threshold(scores(fit(x,seed),val)['prob'])
                    rows.append(dict(model=model,goal=goal,version=version,seed=seed,
                                     threshold=float(t),validation_ba=float(ba)))
    write(root/'validation_trigger.csv',rows)
    return any(r['validation_ba'] < .8 for r in rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    directory=RUNS/'scene-effects'/('smoke' if args.smoke else 'full')
    include_mlp = args.smoke or validation_trigger(directory)
    for model in ('lewm','flow_jepa'):
        for goal in ('wood','stone'):
            analyze(directory,goal,model,args.smoke,include_mlp)
