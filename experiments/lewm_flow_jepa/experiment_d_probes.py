"""Read-only diagnostic on current original embeddings. No predicted inputs."""
import json
import numpy as np
import torch
from torch import nn
from followup_analysis import fit, scores, CFG
from experiment_d_metrics import SEEDS, write

DIRS='NESW'


def labels(pairs, mined):
    stone=np.array([DIRS.index(p[0]) for p in pairs])
    grass=np.array([DIRS.index(p[1]) for p in pairs])
    return dict(pickaxe=np.tile([1,0,1,0],len(pairs)),
                facing=np.stack([stone,stone,grass,grass],1).flatten(),
                stone=np.repeat(stone,4),facing_stone=np.tile([1,1,0,0],len(pairs)),
                mining=mined.astype(int).flatten())


def matrix(y,p,n):
    cm=np.bincount(y*n+p,minlength=n*n).reshape(n,n)
    present=cm.sum(1)>0
    return cm, (cm.diagonal()[present]/cm.sum(1)[present]).mean()


def direction(train,y,inputs,seed,mlp):
    # Three known classes, with the same standardization, LR and class weighting as binary.
    torch.manual_seed(seed)
    mean,sd=train.mean(0),train.std(0).clamp_min(1e-5)
    net=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,3)) if mlp else nn.Linear(128,3)
    loss=nn.CrossEntropyLoss(weight=1/torch.tensor(np.bincount(y),dtype=torch.float32))
    opt=torch.optim.AdamW(net.parameters(),lr=CFG['lr'])
    for _ in range(CFG['epochs']):
        opt.zero_grad()
        loss(net((train-mean)/sd),torch.tensor(y)).backward()
        opt.step()
    with torch.no_grad():
        return {k:net((x-mean)/sd).argmax(1).numpy() for k,x in inputs.items()}


def probe(model,inputs,targets,out):
    rows=[]
    for target,y in targets['train'].items():
        binary=target not in ['facing','stone']
        n=2 if binary else 4
        def log(name,seed,pred,threshold=''):
            for split,p in pred.items():
                truth=targets[split][target]
                cm,ba=matrix(truth,p,n)
                supported=binary or not (truth==3).any()
                rows.append(dict(model=model,target=target,probe=name,seed=seed,split=split,
                                 threshold=threshold,balanced_accuracy=ba if supported else 'unsupported',
                                 counts=json.dumps(cm.sum(1).tolist()),confusion=json.dumps(cm.tolist())))
        log('majority',0,{k:np.full(len(x),np.bincount(y).argmax()) for k,x in inputs.items()})
        if target=='mining':
            log('pickaxe_rule',0,{k:t['pickaxe'] for k,t in targets.items()})
        for seed in SEEDS:
            for name in ['linear','mlp']:
                if not binary:
                    log(name,seed,direction(inputs['train'],y,inputs,seed,name=='mlp'))
                    continue
                net=fit(inputs['train'],seed,name=='mlp',torch.tensor(y,dtype=torch.float32))
                prob={k:scores(net,x)['prob'].numpy() for k,x in inputs.items()}
                val=prob['val']
                choices=np.unique(np.append(val,.5))
                t=max(choices,key=lambda a:(matrix(targets['val'][target],val>=a,2)[1],-abs(a-.5)))
                log(name,seed,{k:p>=t for k,p in prob.items()},t)
    write(out/f'{model}_probes.csv',rows)
