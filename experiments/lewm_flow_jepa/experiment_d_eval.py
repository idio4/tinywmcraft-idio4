"""One-step frozen evaluation and deterministic aggregation of Experiment D."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import one_hot

from experiment_c import _load_adapter_no_head, _hash_visual_space, ACTION_SEQUENCES
from failure_localization import checkpoints
from experiment_d_metrics import OUT, MODELS, SEEDS, ARMS, aggregate, contrasts, effects, write
from experiment_d_probes import labels, probe

HERE=Path(__file__).parent
SPLITS=('train','val','test1','test2','test3')
DATA=OUT/'dev'
RESULT=OUT/'evaluation'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(split):
    rows=json.loads((DATA/split/'layouts.json').read_text())
    return (np.array([r['seed'] for r in rows]),np.array([r['pair'] for r in rows]),
            np.array([r['sapling'] for r in rows],bool),np.array([r['mined'] for r in rows]))


def features(model,split):
    return torch.from_numpy(np.load(DATA/split/f'context_{model}.npy'))


def actual(model,split):
    x=np.load(DATA/split/f'next_latent_{model}.npy')
    return effects(x[:,:,:,None,:])


@torch.inference_mode()
def predict(net,model,history,ids,draws):
    # Identical action order and noise keys to C. Batch layouts only in eval mode.
    flow=model=='flow_jepa'
    actions=torch.from_numpy(ACTION_SEQUENCES) if flow else torch.tensor([[0,0],[0,5]])
    predictions=[]
    for start in range(0,len(ids),max(1,256//(8*draws))):
        keys=ids[start:start+max(1,256//(8*draws))]
        n=len(keys)
        ctx=history[start:start+n,:,None,None].expand(n,4,2,draws,2,128).reshape(-1,2,128)
        seq=actions[None,None,:,None].expand(n,4,2,draws,-1).reshape(len(ctx),-1)
        act=net.action_encoder(one_hot(seq,17).float())
        if flow:
            noise=torch.stack([torch.randn(draws,8,1,128,generator=torch.Generator().manual_seed(int(k)))
                               for k in keys])
            noise=noise[:,None,None].expand(n,4,2,draws,8,1,128).reshape(-1,8,1,128)
            assert net.num_flow_steps==8
            z=net.predict(ctx.unsqueeze(2),act,horizon=8,noise=noise)[:,0,0]
        else:
            z=net.predict(ctx,act)[:,-1]
        predictions.append(z.reshape(n,4,2,draws,128).numpy())
    result=np.concatenate(predictions)
    assert np.isfinite(result).all()
    return result


def variants(model,seeds):
    for arm in ARMS:
        if arm in ('original','B_aux'):
            yield arm,0,checkpoints(model)[arm]
        else:
            for seed in seeds:
                yield arm,seed,OUT/'main'/str(seed)/model/arm/f'{model}.pt'


def cache(model,seeds,splits):
    for arm,seed,path in variants(model,seeds):
        start=time.monotonic()
        adapter,_=_load_adapter_no_head(model,path)
        net=adapter.model
        if arm=='original':
            reference=_hash_visual_space(net)
        assert _hash_visual_space(net)==reference
        if seed:
            assert torch.load(path,weights_only=False,map_location='cpu')['metadata']['updates']==500
        draws=4 if model=='flow_jepa' else 1
        folder=RESULT/model/f'{arm}_{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        meta=folder/'cache.json'
        identity=dict(checkpoint=digest(path),visual=reference,code=digest(Path(__file__)))
        old=json.loads(meta.read_text()) if meta.exists() else {}
        if old:
            assert all(old[k]==v for k,v in identity.items())
        for split in splits:
            out=folder/f'{split}.npy'
            if split in old:
                assert old[split]==digest(out)
                continue
            ids=read(split)[0]
            ctx=features(model,split)
            pred=predict(net,model,ctx,ids,draws)
            if split=='train' and arm=='original':
                rgb=np.load(DATA/split/'contexts.npy',mmap_mode='r')
                for i in range(4):
                    ref=adapter.predict(rgb[0,i].copy(),[0,0],ACTION_SEQUENCES,draws,int(ids[0]))[:,:,0]
                    np.testing.assert_allclose(pred[0,i],ref.numpy(),atol=2e-5,rtol=2e-5)
            if split.startswith('test') and draws==4 and arm in ['D1','D3','D4']:
                extra=predict(net,model,ctx[:16],ids[:16],16)
                np.testing.assert_allclose(extra[:,:,:,:4],pred[:16],atol=2e-5,rtol=2e-5)
                extra[:,:,:,:4]=pred[:16]
                np.save(folder/f'{split}_16.npy',extra)
            np.save(out,pred)
            old[split]=digest(out)
        old.update(identity)
        old['seconds']=old.get('seconds',0)+time.monotonic()-start
        meta.write_text(json.dumps(old,indent=2))
        print(model,arm,seed,round(time.monotonic()-start,2),flush=True)


def analyze(model,seeds,splits):
    constant=contrasts(actual(model,'train'))['J'].mean(0)
    detail,rows=[],[]
    for split in splits:
        ids,pairs,sapling,_=read(split)
        real=actual(model,split)
        for tag in (['main','first16_four','first16_sixteen'] if split.startswith('test') and
                    model=='flow_jepa' and seeds else ['main']):
            preds={}
            n=len(ids) if tag=='main' else 16
            for arm,seed,_ in variants(model,seeds):
                if tag!='main' and arm not in ['D1','D3','D4']:
                    continue
                suffix='_16' if tag=='first16_sixteen' else ''
                path=RESULT/model/f'{arm}_{seed}'/f'{split}{suffix}.npy'
                preds[arm,seed]=effects(np.load(path)[:n])
            records,metrics=aggregate(model,split,ids[:n],pairs[:n],sapling[:n],real[:n],preds,constant,tag)
            detail.extend(records)
            rows.extend(metrics)
    write(RESULT/f'{model}_layouts.csv',detail)
    write(RESULT/f'{model}_metrics.csv',rows)


def probes(model,splits):
    inputs,targets={},{}
    for split in splits:
        _,pairs,_,mined=read(split)
        ctx=features(model,split)[:,:,-1]
        inputs[split]=ctx.reshape(-1,128)
        targets[split]=labels(pairs,mined)
        if split=='test3':
            for key,mask in [('stoneW',[p[0]=='W' for p in pairs]),('grassW',[p[1]=='W' for p in pairs])]:
                name=split+'_'+key
                inputs[name]=ctx[mask].reshape(-1,128)
                targets[name]=labels(pairs[mask],mined[mask])
    probe(model,inputs,targets,RESULT)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['dev','probes','infer','tables'])
    parser.add_argument('--model',choices=MODELS)
    args=parser.parse_args()
    torch.set_num_threads(4)
    RESULT.mkdir(exist_ok=True,parents=True)
    for model in ([args.model] if args.model else MODELS):
        if args.stage=='dev':
            cache(model,[],SPLITS[:2])
            probes(model,SPLITS[:2])
            analyze(model,[],SPLITS[:2])
        else:
            from experiment_d_lock import verify
            verify()
            if args.stage=='probes':
                probes(model,SPLITS)
            elif args.stage=='infer':
                cache(model,SEEDS,SPLITS)
            else:
                analyze(model,SEEDS,SPLITS)
