"""Reproduce the two development histories and generate locked test scenes with DO and NOOP only."""
import hashlib
import json
import jax
import numpy as np
import torch

from experiment_d import layout_specs, _stone_layout_state, _inv_values, _inventory
from experiment_d_eval import DATA, MODELS, checkpoints, _load_adapter_no_head
from experiment_d_lock import verify, SPLITS
from experiment_d_metrics import write
from mechanics_eval.scenarios import Engine, catalog, u8
from counterfactual_finetune import encode_cached
from craftax.craftax_classic.constants import BlockType


def collect(engine,spec,split):
    out=DATA/split
    layouts=layout_specs(split)
    context=np.empty((len(layouts),4,2,63,63,3),np.uint8)
    rgb=np.empty_like(context)
    rows=[]
    for i,r in enumerate(layouts):
        seed,s,g=r['seed'],r['stone_direction'],r['grass_direction']
        key=jax.random.PRNGKey(seed+500000)
        initial,pos=_stone_layout_state(engine,spec,seed,s,s,1)
        assert s!=g
        r.update(mined=[],sapling=False)
        for j,facing in enumerate([s,s,g,g]):
            state=initial.replace(player_direction=facing,inventory=_inventory(initial,wood_pickaxe=int(j%2==0)))
            context[i,j,0]=u8(engine.render(state))
            _,base,*_=engine.step(jax.random.fold_in(key,0),state,0)
            context[i,j,1]=u8(engine.render(base))
            before=_inv_values(base)
            assert before['stone']==before['stone_pickaxe']==before['iron_pickaxe']==0
            assert int(base.player_direction)==facing and int(base.map[pos])==BlockType.STONE.value
            for k,action in enumerate([0,5]):
                _,after,*_=engine.step(jax.random.fold_in(key,1),base,action)
                rgb[i,j,k]=u8(engine.render(after))
                change={name:v-before[name] for name,v in _inv_values(after).items() if v!=before[name]}
                gain=change.get('stone',0)
                if action:
                    r['mined'].append(gain)
                    r['sapling'] |= bool(change.get('sapling',0))
                rows.append(dict(seed=seed,pair=r['pair'],condition='ABCD'[j],action=action,
                                 before=before['stone'],after=int(after.inventory.stone),
                                 tile_before=int(base.map[pos]),tile_after=int(after.map[pos]),
                                 inventory=json.dumps(change,sort_keys=True),
                                 mismatch=gain!=int(j==0 and k==1) or
                                 (int(after.map[pos])!=int(base.map[pos]))!=bool(gain)))
    out.mkdir(exist_ok=True,parents=True)
    write(out/'replay.csv',rows)
    assert not any(row['mismatch'] for row in rows)
    if split in ['train','val']:
        for name,x in [('contexts',context),('next_rgb',rgb)]:
            np.testing.assert_array_equal(np.load(out/f'{name}.npy'),x)
        original=json.loads((out/'layouts.json').read_text())
        assert all((a['sapling'],a['mined'])==(b['sapling'],b['mined']) for a,b in zip(layouts,original))
        return
    (out/'layouts.json').write_text(json.dumps(layouts,indent=2))
    np.save(out/'contexts.npy',context)
    np.save(out/'next_rgb.npy',rgb)
    hashes={hashlib.sha256(x).hexdigest() for arr in (context,rgb) for x in arr.reshape(-1,63,63,3)}
    (out/'rgb_sha256.txt').write_text('\n'.join(sorted(hashes))+'\n')
    for model in MODELS:
        adapter,_=_load_adapter_no_head(model,checkpoints(model)['original'])
        for name,x in [('context',context),('next_latent',rgb)]:
            z=encode_cached(adapter.model,x.reshape(-1,1,63,63,3),'cpu',chunk=64)
            np.save(out/f'{name}_{model}.npy',z.reshape(len(layouts),4,2,128).numpy())


if __name__=='__main__':
    verify()
    torch.set_num_threads(3)
    engine=Engine()
    spec=next(item for item in catalog() if item.name=='gather_stone')
    for split in SPLITS:
        collect(engine,spec,split)
        print('Replayed',split,flush=True)
    verify()
