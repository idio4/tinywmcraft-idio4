"""Check split separation, archived frame overlap and preprocessed direction cues."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from experiment_d_lock import OUT, SPLITS, verify
from experiment_d_eval import DATA, MODELS, read, checkpoints, _load_adapter_no_head

RUNS=OUT.parent
ROOT=RUNS.parent


def overlap():
    hashes,ids,seen,checks=set(),set(),{},{}
    for split in SPLITS:
        keys=set((DATA/split/'rgb_sha256.txt').read_text().splitlines())
        seeds=set(read(split)[0])
        assert keys and not seeds.intersection(ids) and not hashes.intersection(keys)
        hashes.update(keys)
        ids.update(seeds)
        seen[split]=len(keys)

    def check(f,keys,seeds=()):
        checks[str(f.relative_to(ROOT))]=dict(rgb=len(hashes.intersection(keys)),ids=len(ids.intersection(seeds)))

    for f in [*RUNS.glob('experiment-c/*/rgb_sha256.txt'),*OUT.glob('smoke/*/rgb_sha256.txt')]:
        check(f,f.read_text().splitlines(),[r['seed'] for r in json.loads((f.parent/'layouts.json').read_text())])
    for f in RUNS.glob('scene-effects/*/rgb_hashes/*.txt'):
        check(f,f.read_text().splitlines())
    for f in RUNS.glob('scene-effects/*/run_manifest.json'):
        def ranges(x):
            if isinstance(x,list):
                for v in x:
                    yield from ranges(v)
            elif isinstance(x,dict):
                for k,v in x.items():
                    if k=='seed_range':
                        yield from range(v[0],v[1]+1)
                    else:
                        yield from ranges(v)
        check(f,[],ranges(json.loads(f.read_text())))
    for f in [*RUNS.glob('*-full/*.npz'),*RUNS.glob('repair-paired/*.npz'),
              *RUNS.glob('failure-localization/*/*.npz'),*ROOT.glob('data/labeled*.npz')]:
        with np.load(f) as a:
            seeds=[]
            if 'records' in a.files:
                seeds=[r['seed'] for r in json.loads(str(a['records'])) if 'seed' in r]
            elif 'episode_seeds' in a.files:
                seeds=a['episode_seeds'].flatten()
            check(f,(hashlib.sha256(x).hexdigest() for k in ('contexts','frames','branch_frames')
                     if k in a.files for x in a[k].reshape(-1,63,63,3)),seeds)
    f=ROOT/'data/train.npz.frames.npy'
    frames=np.load(f,mmap_mode='r').reshape(-1,63,63,3)
    check(f,(hashlib.sha256(x).hexdigest() for x in frames))
    result=dict(unique_rgb=seen,archive_matches=checks,pretraining_frames=len(frames),
                limitation='Source seeds absent from the pretraining archive. Only recorded IDs checked.')
    (OUT/'overlap.json').write_text(json.dumps(result,indent=2))
    assert not any(v['ids'] or v['rgb'] for v in checks.values()),'Review overlap before analysis'


@torch.inference_mode()
def visibility():
    report={}
    for model in MODELS:
        adapter,_=_load_adapter_no_head(model,checkpoints(model)['original'])
        net=adapter.model
        captured=[]
        hook=net.encoder.patch.register_forward_hook(
            lambda module,args,out: captured.append((args[0].clone(),out.clone())))
        for split in SPLITS:
            frames=torch.from_numpy(np.load(DATA/split/'contexts.npy'))
            flat=frames.flatten(0,1).permute(0,1,4,2,3)
            for batch in flat.split(32):
                net.encode({'pixels':batch})
            x,y=[torch.cat(items).reshape(len(frames),4,2,-1) for items in zip(*captured)]
            captured.clear()
            assert torch.equal(x,flat.float().reshape_as(x)/255)
            stats={}
            for key,a,b in [('face_tool',0,2),('face_empty',1,3),('tool_stone',0,1),('tool_grass',2,3)]:
                stats[key]=[float((t[:,a]-t[:,b]).norm(dim=-1).min()) for t in (x,y)]
                assert min(stats[key])>0
            report[model+'_'+split]=stats
        hook.remove()
    (OUT/'visibility.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    verify()
    torch.set_num_threads(4)
    overlap()
    visibility()
