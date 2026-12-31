"""Regenerate report tables and examples from saved per-layout and summary data."""
import csv
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw
from experiment_d_metrics import OUT, MODELS, SEEDS, ARMS
from experiment_d_eval import DATA, RESULT, read


def rows(model,kind):
    with (RESULT/f'{model}_{kind}.csv').open() as f:
        yield from csv.DictReader(f)


def grid(index,filename):
    rgb=np.load(DATA/'test2'/'contexts.npy',mmap_mode='r')[index]
    branch=np.load(DATA/'test2'/'next_rgb.npy',mmap_mode='r')[index]
    image=Image.new('RGB',(558,548),'white')
    draw=ImageDraw.Draw(image)
    for i,label in enumerate(['History 1','History 2','Actual NOOP','Actual DO']):
        draw.text((34+i*132,6),label,fill='black')
    for i,label in enumerate('ABCD'):
        draw.text((8,78+i*130),label,fill='black')
        for j,frame in enumerate([*rgb[i],*branch[i]]):
            image.paste(Image.fromarray(frame).resize((126,126),Image.Resampling.NEAREST),
                        (30+132*j,26+i*130))
    image.save(RESULT/filename)


def tables():
    lines=['# Experiment D measurements','',
           'Scores are percentage reductions against zero. Differences use percentage points. '
           'Intervals resample layouts within assignments and condition on the three fitted seeds. '
           'Distances are Euclidean within each encoder. A dash denotes an unsupported class or contrast.','']
    main=['| Model | Arm | Train | Validation | Test 1 | Test 2 [95% interval] | West stone | West grass |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for model,label in zip(MODELS,['LeWM','Flow-JEPA']):
        data={(r['group'],r['arm'],r['metric'],r['seed'],r['draws']):r for r in rows(model,'metrics')}
        def get(a,g='test2',k='J_pct',seed='mean',tag='main',ci=False):
            r=data.get((g,a,k,str(seed),tag))
            if r is None:return '—'
            def fmt(key):
                val=float(r[key])
                if not np.isfinite(val):return '—'
                return f'{val:.5f}' if abs(val)<.1 else f'{val:.4f}'
            return fmt('value')+(f" [{fmt('low')}, {fmt('high')}]" if ci else '')
        def row(values):return '| '+' | '.join(map(str,values))+' |'
        def header(title,cols):
            lines.extend(['','### '+title,'',row(cols),'|---|'+'---:|'*(len(cols)-1)])
        lines+=['','## '+label]
        groups=['train','val','test1','test2','test3_stoneW','test3_grassW']
        arms=[*ARMS,'constant']
        for a in arms:
            main.append(row([label,a,*[get(a,g,ci=g=='test2') for g in groups]]))
        header('Paired joint score changes',['Comparison',*groups])
        for a in ['D3-D1','D3-D2','D4-D3','D0-original']:
            lines.append(row([a,*[get(a,g,ci=True) for g in groups]]))
        header('Test 2 by training seed',['Arm',*SEEDS,'Mean','Without saplings'])
        for a in [*ARMS[2:],'D3-D1','D3-D2','D4-D3','D0-original']:
            lines.append(row([a,*[get(a,seed=s) for s in SEEDS],get(a),get(a,'test2_no_sapling',ci=True)]))
        header('Test 2 effect errors and contrasts',['Arm','A','B','C','D','AB %','AC %','Real CD','Pred CD','CD error'])
        for a in ARMS:
            lines.append(row([a,*[get(a,k=k) for k in ['A_error','B_error','C_error','D_error','AB_pct',
                                                      'AC_pct','CD_real','CD_pred','CD_error']]]))
        directions=['test1_NE','test1_ES','test1_SN','test2_EN','test2_SE','test2_NS',
                    'test3_WN','test3_WS','test3_NW','test3_SW']
        header('Direction assignments',['Arm',*directions])
        for a in arms:
            lines.append(row([a,*[get(a,g) for g in directions]]))
        if model=='flow_jepa':
            header('Flow draws on the first 16 layouts per test',['Split and arm','4 draws','16 draws'])
            for g in ['test1','test2','test3']:
                for a in ['D1','D3','D4']:
                    lines.append(row([g+' '+a,*[get(a,g,tag=t,ci=True) for t in ['first16_four','first16_sixteen']]]))
        probe=defaultdict(list)
        for r in rows(model,'probes'):
            if r['balanced_accuracy']!='unsupported':
                probe[r['target'],r['probe'],r['split']].append(float(r['balanced_accuracy']))
        header('Probe balanced accuracy in percent',['Target','Readout',*groups])
        for target in ['pickaxe','facing','stone','facing_stone','mining']:
            for name in ['majority','linear','mlp']+(['pickaxe_rule'] if target=='mining' else []):
                lines.append(row([target,name,*[f'{100*np.mean(probe[target,name,g]):.2f}'
                                if probe[target,name,g] else '—' for g in groups]]))
        raw=defaultdict(list)
        for r in rows(model,'layouts'):
            if r['split']=='test2' and r['draws']=='main' and r['arm'] in ['D1','D3']:
                raw[int(r['layout']),r['arm']].append([float(r[k]) for k in
                    ('A_error','B_error','C_error','D_error','J_real','J_pred','J_mse')])
        ids,pairs,_,_=read('test2')
        avg={k:np.mean(v,0) for k,v in raw.items()}
        worst=max(range(len(ids)),key=lambda i:avg[ids[i],'D3'][-1]-avg[ids[i],'D1'][-1])
        header('First layout and largest D3 regression relative to D1',
               ['Layout and arm','A error','B error','C error','D error','Real J','Pred J','Squared J error'])
        for i,file in [(0,'example.png'),(worst,model+'_counterexample.png')]:
            grid(i,file)
            for a in ['D1','D3']:
                lines.append(row([f'{ids[i]} {pairs[i]} {a}',*[f'{v:.7g}' for v in avg[ids[i],a]]]))
        lines+=['',f'![First quartet](example.png)','','![Largest regression]('+model+'_counterexample.png)']
    (RESULT/'summary.md').write_text('\n'.join(main)+'\n')
    (RESULT/'tables.md').write_text('\n'.join(lines[:3]+['']+main+lines[3:])+'\n')


if __name__=='__main__':
    tables()
