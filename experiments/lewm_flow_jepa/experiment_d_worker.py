"""ClearML entry point. Identical split lock, independent initializations and resumable seed archives."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
import zipfile
from pathlib import Path

os.environ['JAX_PLATFORMS']='cpu'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT)]
OUT=ROOT/'runs/experiment-d'
B_ID='3366873a91d74fca9d992a48d8802455'
HASHES={'lewm':['495be4b0167835b052a776a90e2860ae8398a5ccd70fdcd0739b9fb99e2e8649',
                'f10d57c84d28a20e2934a09f116dd81e2f5c88f3931f17181efba301427581ca'],
        'flow_jepa':['d93bafb4a17844caa753710d0a265a5e9a7db38633f0178b5c48c1ebd121c5bf',
                     'd51d144a7502d0e6c26453da15794fa559919a71d262906c1edc231f0bab0369']}


def configure_minio_output_bucket():
    from clearml.storage.helper import StorageHelper
    from clearml import Task
    uri=Task.get_task(task_id=B_ID).get_parameters()['Args/lewm_checkpoint']
    cfg=StorageHelper._s3_configurations.get_config_by_uri(uri)
    if not cfg or not cfg.is_valid():
        raise RuntimeError('Worker needs project bucket configuration')
    StorageHelper.add_aws_configuration(cfg,_test_config=False)


def install(url,path,sha=None):
    from goal_heads import local_copy
    source=local_copy(url)
    if sha:
        assert hashlib.sha256(source.read_bytes()).hexdigest()==sha
    path.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,path)


def assets(full):
    from clearml import Task
    from failure_localization import checkpoints
    from clearml import StorageManager
    b=Task.get_task(task_id=B_ID)
    for model,digests in HASHES.items():
        install(b.get_parameters()[f'Args/{model}_checkpoint'],checkpoints(model)['original'],digests[0])
        install(b.artifacts[f'interaction__{model}__{model}.pt'].url,checkpoints(model)['B_aux'],digests[1])
    print('Four verified checkpoints',flush=True)
    data=Task.get_task(task_id='34f3479b697f4589bc7226b57ec77c96').get_parameters()['Args/data']
    install(data,ROOT/'data/train.npz')
    if full:
        base=b.get_parameters()['Args/lewm_checkpoint'].split('/models/')[0]
        audit=Path(StorageManager.get_local_copy(remote_url=base+'/craftax-experiment-d-inputs/craftax-d-replay-audit-v1.zip',extract_archive=False))
        assert hashlib.sha256(audit.read_bytes()).hexdigest()=='648bb862601fe8d8a9cc62ac52efaf9a10d458ee1be66d73da46c53daac942d0'
        with zipfile.ZipFile(audit) as z:
            z.extractall(ROOT)
        for task,folder in [(b,'interaction-full'),(Task.get_task(task_id='37125a49397d49d3baaf9440dc1c9cd3'),'counterfactual-full')]:
            for key,artifact in task.artifacts.items():
                if key.endswith('.npz'):
                    install(artifact.url,ROOT/'runs'/folder/key)


def upload(task,name,files):
    path=OUT.parent/(name+'.zip')
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in files:
            if f.is_file():
                z.write(f,f.relative_to(OUT))
    print('Uploading',name,path.stat().st_size,flush=True)
    if not task.upload_artifact(name,artifact_object=str(path),wait_on_upload=True):
        raise RuntimeError('Upload failed '+name)


def main():
    from clearml import Task
    configure_minio_output_bucket()
    task=Task.init(project_name='Craftax JEPA',task_name='Experiment D',reuse_last_task_id=True,
                   auto_connect_frameworks=False)
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['smoke','full'],required=True)
    parser.add_argument('--resume',default='')
    parser.add_argument('--output-uri',default='')
    args=parser.parse_args()
    import torch
    import importlib.metadata
    import experiment_d as d
    import experiment_d_replay as replay
    import experiment_d_eval as ev
    import experiment_d_lock as lock
    import experiment_d_scenes as scenes
    import experiment_d_audit as audit
    from experiment_d_tables import tables
    from mechanics_eval.scenarios import Engine,catalog
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available()
    OUT.mkdir(exist_ok=True,parents=True)
    env=dict(gpu=torch.cuda.get_device_name(0),python=platform.python_version(),cuda=torch.version.cuda,
             packages={k:importlib.metadata.version(k) for k in ['torch','numpy','craftax','jax','clearml','einops']},
             task=task.id,mode=args.mode)
    print(env,flush=True)
    (OUT/'environment.json').write_text(json.dumps(env,indent=2))
    lock.LOCK.write_bytes((HERE/'experiment_d_protocol.json').read_bytes())
    lock.verify()
    assets(args.mode=='full')
    smoke=args.mode=='smoke'
    timings=[]
    def record(phase,wall,cpu):
        torch.cuda.synchronize()
        timings.append(dict(phase=phase,wall_seconds=time.monotonic()-wall,
                            process_cpu_seconds=time.process_time()-cpu))
        (OUT/'timings.json').write_text(json.dumps(timings,indent=2))
    start,cpu=time.monotonic(),time.process_time()
    for model in ev.MODELS:
        replay.run(model,smoke,device="cuda")
    record('D0 cache',start,cpu)
    start,cpu=time.monotonic(),time.process_time()
    import numpy as np
    d0_counts={}
    for archive in (OUT/'d0').glob('*/*.npz'):
        with np.load(archive) as cache:
            actions=cache['actions'][:,:,1]
            d0_counts[str(archive.relative_to(OUT))]=np.bincount(actions.flatten(),minlength=17).tolist()
    (OUT/'d0_first_actions.json').write_text(json.dumps(d0_counts,indent=2))
    dev=OUT/('smoke' if smoke else 'dev')
    d.prepare_dev(dev,smoke=smoke,device='cpu')
    record('Simulator and encoding',start,cpu)
    if smoke:
        d.run_smoke(data_dir=dev,d0_root=OUT/'d0',out=dev/'training',updates=2,device='cuda')
        ev.DATA=dev
        ev.RESULT=dev/'evaluation'
        for model in ev.MODELS:
            ev.cache(model,[],ev.SPLITS[:2])
            ev.probes(model,ev.SPLITS[:2])
            ev.analyze(model,[],ev.SPLITS[:2])
        upload(task,'smoke',[p for p in OUT.rglob('*') if p.suffix not in ['.npy','.npz','.pt']])
    else:
        import unittest
        suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_experiment_d*.py')
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise RuntimeError('Experiment D checks failed')
        if args.resume:
            parent=Task.get_task(task_id=args.resume)
            for key,artifact in parent.artifacts.items():
                if key in ['memorization','seed3072','seed3073','seed3074']:
                    with zipfile.ZipFile(artifact.get_local_copy(extract_archive=False)) as z:
                        z.extractall(OUT)
        if not (OUT/'memorization').exists():
            start,cpu=time.monotonic(),time.process_time()
            d.run_memorization(data_dir=dev,out=OUT/'memorization',updates=500,device='cuda')
            record('Memorization',start,cpu)
            upload(task,'memorization',(OUT/'memorization').rglob('*'))
        for seed in ev.SEEDS:
            folder=OUT/'main'/str(seed)
            if not folder.exists():
                start,cpu=time.monotonic(),time.process_time()
                d.run_seed(seed,dev,OUT/'d0',OUT,updates=500,device='cuda')
                record('Seed '+str(seed),start,cpu)
            assert len(list(folder.rglob('*.pt')))>=10
            hashes={str(f.relative_to(OUT)):hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in folder.rglob('*.pt')}
            (folder/'checkpoint_hashes.json').write_text(json.dumps(hashes,indent=2))
            if not args.resume or 'seed'+str(seed) not in parent.artifacts:
                upload(task,'seed'+str(seed),folder.rglob('*'))
        lock.verify()
        start,cpu=time.monotonic(),time.process_time()
        engine=Engine()
        spec=next(item for item in catalog() if item.name=='gather_stone')
        for split in ev.SPLITS:
            scenes.collect(engine,spec,split)
            print('Replayed',split,flush=True)
        lock.verify()
        audit.overlap()
        audit.visibility()
        ev.RESULT.mkdir(exist_ok=True,parents=True)
        for model in ev.MODELS:
            ev.probes(model,ev.SPLITS)
            ev.cache(model,ev.SEEDS,ev.SPLITS)
            ev.analyze(model,ev.SEEDS,ev.SPLITS)
        upload(task,'raw_evaluation',ev.RESULT.rglob('*'))
        tables()
        before=(ev.RESULT/'tables.md').read_bytes()
        for model in ev.MODELS:
            ev.analyze(model,ev.SEEDS,ev.SPLITS)
        tables()
        assert before==(ev.RESULT/'tables.md').read_bytes()
        record('Audit and evaluation',start,cpu)
        upload(task,'evaluation',[p for p in OUT.rglob('*') if p.relative_to(OUT).parts[0] not in
               ['main','memorization','smoke'] and p.name!='branch_rgb.npy' and p.suffix!='.npz'])
    task.close()


if __name__=='__main__':
    main()
