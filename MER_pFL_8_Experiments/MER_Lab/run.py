"""CLI for paired personalized federated learning experiments."""
import argparse, csv, json, platform, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from src.core import synthetic
from src.experiment import evaluate, prepare

def options(argv=None):
    p=argparse.ArgumentParser()
    for k,v in dict(seed=0,seeds=1,mods=2,rounds=25,steps=8,lr=.8,prox=.05,
                    risk=1.,noise=3.,k=8,cal=8,data='',out='runs/demo').items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--scenario',choices=['clean','noise','drift'],default='clean')
    a=p.parse_args(argv)
    if min(a.seed,a.k,a.cal,a.prox,a.risk,a.noise)<0 or a.cal==1 or min(a.seeds,a.steps,a.rounds,a.lr)<=0 or not 2<=a.mods<=4:
        p.error('Check nonnegative parameters, mods 2..4, cal=0 or >=2 and positive training counts')
    return a

def save(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def summarize(rows):
    # Same resampling indices for all methods within a run.
    grouped=defaultdict(list)
    for r in rows:
        grouped[r['method']].append(r)
    summary=[]
    for name,group in grouped.items():
        units=defaultdict(list)
        for r in group:
            units[r['seed']].append(r['delta'])
        if len(units)==1:
            units.clear()
            for r in group:
                units[r['client']].append(r['delta'])
        values=np.array([np.mean(v) for v in units.values()])
        draws=np.random.default_rng(42).choice(values,(2000,len(values))).mean(1)
        lo,hi=np.quantile(draws,[.025,.975])
        summary.append(dict(method=name,**{k:np.mean([r[k] for r in group])
            for k in ('brier','harm','accuracy','macro_f1','late_brier','delta')},
            delta_lo=lo,delta_hi=hi))
    return summary

def main(a):
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    meta=dict(vars(a),python=platform.python_version(),numpy=np.__version__)
    if a.data:
        with np.load(a.data,allow_pickle=False) as z:
            d=dict(z)
        digest=hashlib.sha256()
        with open(a.data,'rb') as f:
            for chunk in iter(lambda:f.read(1048576),b''):
                digest.update(chunk)
        meta['sha256']=digest.hexdigest()
    rows,roles=[],[]
    for seed in range(a.seed,a.seed+a.seeds):
        if not a.data:
            d=synthetic(seed,a.mods)
        for role,ids in zip(['train','prior','test'],prepare(d,seed)[-3:]):
            roles.extend(dict(seed=seed,client=i,role=role) for i in ids)
        rows.extend(evaluate(d,a,seed))
    summary=summarize(rows)
    for key,items in [('detail',rows),('summary',summary),('roles',roles)]:
        save(out/(key+'.csv'),items)
    (out/'config.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(a.data or 'SYNTHETIC',a.scenario,'|',out)
    print('method       Brier   harm    accuracy  macroF1')
    for r in sorted(summary,key=lambda x:x['brier']):
        print(f"{r['method']:12}",*[f'{r[k]:.5f}' for k in ('brier','harm','accuracy','macro_f1')])

if __name__=='__main__':
    main(options())
