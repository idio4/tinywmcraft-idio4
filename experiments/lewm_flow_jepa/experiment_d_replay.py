"""Sample D0 uniformly from the complete original training partition and cache frozen features."""
import json
import time
import numpy as np
import torch

from experiment_d_metrics import OUT, MODELS, SEEDS
from experiment_c import _load_adapter_no_head, sha256_file
from failure_localization import checkpoints
from train_model import WindowDataset, episode_keys, split_fingerprint


def run(model,smoke,device="cpu"):
    start=time.monotonic()
    path=checkpoints(model)['original']
    adapter,cfg=_load_adapter_no_head(model,path)
    adapter.model.to(device)
    ds=WindowDataset(OUT.parents[1]/'data/train.npz',model,cfg,'train')
    all_keys=set(episode_keys(ds.archive['episode_ids'],ds.archive['source_stream_ids']))
    fingerprint=split_fingerprint(ds.keys,all_keys-ds.keys)
    assert fingerprint==torch.load(path,map_location='cpu',weights_only=False)['metadata']['split_fingerprint']
    frames=ds.frames.reshape(-1,63,63,3)
    length=3 if model=='lewm' else 10
    folder=OUT/'d0'/model
    folder.mkdir(parents=True,exist_ok=True)
    steps=2 if smoke else 500
    entries=np.array(ds.entries)
    for seed in SEEDS[:1] if smoke else SEEDS:
        dest=folder/('smoke.npz' if smoke else f'{seed}.npz')
        if dest.exists():
            continue
        rng=np.random.default_rng(seed+2000)
        idx=rng.permutation(len(entries))[:steps*68].reshape(steps,68)
        col,t=entries[idx].transpose(2,0,1)
        offsets=t[...,None]+np.arange(length)
        positions=offsets*ds.frames.shape[1]+col[...,None]
        actions=ds.actions[offsets[...,:-1],col[...,None]].astype(np.int64)
        ids,lookup=np.unique(positions,return_inverse=True)
        emb=np.empty((len(ids),128),np.float32)
        with torch.inference_mode():
            for i in range(0,len(ids),128):
                x=torch.from_numpy(frames[ids[i:i+128]]).permute(0,3,1,2).unsqueeze(1)
                emb[i:i+128]=adapter.model.encode({'pixels':x.to(device)})['emb'].reshape(-1,128).cpu().numpy()
                if i%12800==0:
                    print(model,seed,i,len(ids),round(time.monotonic()-start,1),flush=True)
        assert np.isfinite(emb).all()
        with dest.with_suffix('.tmp').open('wb') as f:
            np.savez(f,emb=emb[lookup].reshape(*positions.shape,128),actions=actions,indices=idx,
                     stream=col,start_t=t)
        dest.with_suffix('.tmp').replace(dest)
        info=dict(model=model,seed=seed,checkpoint=sha256_file(path),fingerprint=fingerprint,
                  windows=len(entries),unique_frames=len(ids),sampled=int(idx.size),
                  seconds=time.monotonic()-start,sha256=sha256_file(dest))
        dest.with_suffix('.json').write_text(json.dumps(info,indent=2))
        print(info,flush=True)
        start=time.monotonic()


if __name__=='__main__':
    torch.set_num_threads(4)
    for smoke in (True,False):
        for model in MODELS:
            run(model,smoke)
