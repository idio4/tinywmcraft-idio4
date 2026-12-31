"""Locked Experiment D estimands. Input effects are [layout, condition, coordinate]."""
import csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'runs/experiment-d'
MODELS = ('lewm','flow_jepa')
SEEDS = (3072,3073,3074)
ARMS = ('original','B_aux','D0','D1','D2','D3','D4')
DIFFS = [('D3','D1'),('D3','D2'),('D4','D3'),('D0','original')]


def write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def effects(x):
    # layout, condition, action [NOOP, DO], draw, latent
    x = x.astype(np.float64)
    return (x[:,:,1] - x[:,:,0]).mean(axis=2)


def contrasts(x):
    a,b,c,d = x.transpose(1,0,2)
    return dict(A=a,B=b,C=c,D=d,AB=a-b,AC=a-c,CD=c-d,J=(a-b)-(c-d))


def score(error, energy):
    return 100 * (1 - np.divide(error,energy,out=np.full_like(error,np.nan,dtype=float),
                                where=energy>1e-12))


def weights(groups):
    # Replicates share a count vector across checkpoints and seeds.
    rng = np.random.default_rng(46412)
    w = np.zeros((2001,len(groups)))
    for g in np.unique(groups):
        idx = np.flatnonzero(groups==g)
        w[1:,idx] = rng.multinomial(len(idx),np.ones(len(idx))/len(idx),2000)
    w[0] = 1
    return w/len(groups)


def measures(real, pred):
    result = {}
    for key in pred:
        y,x = real[key],pred[key]
        result[key+'_error'] = np.linalg.norm(x-y,axis=-1)
        if key in ['AB','AC','J','CD']:
            result[key+'_real'] = np.linalg.norm(y,axis=-1)
            result[key+'_pred'] = np.linalg.norm(x,axis=-1)
        if key in ['AB','AC','J']:
            result[key+'_energy'] = np.square(y).sum(-1)
            result[key+'_mse'] = np.square(x-y).sum(-1)
    return result


def summarize(values, w):
    result = {k:w@v for k,v in values.items()}
    for key in ['AB','AC','J']:
        if key+'_energy' in result:
            result[key+'_pct'] = score(result[key+'_mse'],result[key+'_energy'])
    return result


def masks(split, pairs, sapling):
    yield split, np.ones(len(pairs),bool)
    for pair in sorted(set(pairs)):
        yield split+'_'+pair,pairs==pair
    if split=='test3':
        yield 'test3_stoneW',np.array([p[0]=='W' for p in pairs])
        yield 'test3_grassW',np.array([p[1]=='W' for p in pairs])
    if not sapling.all():
        yield split+'_no_sapling', ~sapling


def aggregate(model, split, ids, pairs, sapling, target, predictions, constant, tag='main'):
    real = contrasts(target)
    samples = {k:measures(real,contrasts(x)) for k,x in predictions.items()}
    samples['constant',0] = measures(real,dict(J=np.broadcast_to(constant,real['J'].shape)))
    detail,rows = [],[]
    for (arm,seed),vals in samples.items():
        for i,layout in enumerate(ids):
            row=dict(model=model,split=split,layout=layout,pair=pairs[i],sapling=int(sapling[i]),
                     arm=arm,seed=seed,draws=tag)
            for k in next(iter(samples.values())):
                row[k]=vals[k][i] if k in vals else ''
            detail.append(row)
    for group,mask in masks(split,pairs,sapling):
        w = weights(pairs[mask])
        default = {'model':model,'group':group,'n':int(mask.sum()),'draws':tag}
        def append(name,seed,k,a,lo='',hi=''):
            ci = np.quantile(a[1:],[.025,.975])
            rows.append(dict(**default,arm=name,seed=seed,metric=k,value=a[0],
                             low=ci[0],high=ci[1],seed_min=lo,seed_max=hi))
        results = {}
        for (arm,seed),vals in samples.items():
            res = summarize({k:v[mask] for k,v in vals.items()},w)
            results.setdefault(arm,[]).append(res)
            if seed:
                for k,v in res.items():
                    append(arm,seed,k,v)
        for a,b in DIFFS:
            if a in results and b in results:
                results[a+'-'+b] = [
                    {k:r[k]-s[k] for k in r}
                    for r,s in zip(results[a],results[b] if len(results[b])>1
                                   else results[b]*len(results[a]))]
                for seed,res in zip(SEEDS,results[a+'-'+b]):
                    for k,v in res.items():
                        append(a+'-'+b,seed,k,v)
        for name,all_seeds in results.items():
            for k in all_seeds[0]:
                data = np.stack([r[k] for r in all_seeds])
                append(name,'mean',k,data.mean(0),data[:,0].min(),data[:,0].max())
    return detail,rows
