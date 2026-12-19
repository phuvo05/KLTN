"""Paired contrast. Negative differences favor A on loss or harm."""
import argparse,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
for key in ('folder','A','B'):
    p.add_argument(key)
p.add_argument('--metric',default='brier',choices=['accuracy','brier','harm','macro_f1','late_brier'])
p.add_argument('--mask',default='all')
a=p.parse_args()
values=defaultdict(dict)
with open(Path(a.folder)/'detail.csv',encoding='utf8') as f:
    for r in csv.DictReader(f):
        if a.mask=='all' or a.mask==r['mask']:
            values[r['seed'],r['client'],r['mask']][r['method']]=float(r[a.metric])
if not values:
    p.error('No rows for that mask')
multi=len(set(k[0] for k in values))>1
groups=defaultdict(list)
for (seed,client,mask),scores in values.items():
    if a.A not in scores or a.B not in scores:
        p.error('Unknown or unmatched method')
    groups[seed if multi else client].append(scores[a.A]-scores[a.B])
x=np.array([np.mean(g) for g in groups.values()])
q=np.random.default_rng(42).choice(x,(5000,len(x))).mean(1)
print(a.A,'-',a.B,a.metric,'mask',a.mask,len(x),'seeds' if multi else 'clients')
print('Mean',x.mean(),'bootstrap 95%',np.quantile(q,[.025,.975]))
