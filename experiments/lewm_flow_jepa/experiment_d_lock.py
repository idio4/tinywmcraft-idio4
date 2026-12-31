"""Write once before test scene generation, verify on every final analysis."""
import hashlib
import json
from pathlib import Path
from experiment_d_metrics import OUT, SEEDS

HERE=Path(__file__).parent
LOCK=OUT/'lock.json'
PAIRS=[['NE','ES','SN']]*3+[['EN','SE','NS'],['WN','WS','NW','SW']]
SPLITS=('train','val','test1','test2','test3')


def protocol():
    paths=['experiment_d_config.json','experiment_d_metrics.py','experiment_d_eval.py',
           'experiment_d_probes.py','experiment_d_lock.py','experiment_d_replay.py','experiment_d_scenes.py','followup_config.json','followup_analysis.py']
    layout_ids={}
    for i,split in enumerate(SPLITS):
        layout_ids[split]=[dict(seed=(110+i)*1000000+j,pair=PAIRS[i][j%len(PAIRS[i])])
                           for j in range(24 if i==1 else 96)]
    return dict(seeds=list(SEEDS),layouts=layout_ids,primary='test2 J_pct D3-D1',
                steps=500,extra='first 16 per test split, D1 D3 D4 Flow only',
                bootstrap='2000 stratified paired layouts, seed 46412',
                example='first test2 layout',counterexample='max seed-mean D3 minus D1 squared joint error per model on test2',
                hashes={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in paths})


def verify():
    spec=protocol()
    assert json.loads(LOCK.read_text())==spec, 'Locked experiment specification changed'
    for split,rows in spec['layouts'].items():
        f=OUT/'dev'/split/'layouts.json'
        if f.exists():
            actual=json.loads(f.read_text())
            assert [(r['seed'],r['pair']) for r in actual]==[(r['seed'],r['pair']) for r in rows],split


if __name__=='__main__':
    if not LOCK.exists():
        assert not any((OUT/'dev'/s).exists() for s in SPLITS[2:])
        OUT.mkdir(exist_ok=True,parents=True)
        LOCK.write_text(json.dumps(protocol(),indent=2)+'\n')
    verify()
    print('Verified',LOCK)
