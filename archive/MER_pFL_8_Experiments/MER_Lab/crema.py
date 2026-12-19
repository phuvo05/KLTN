"""Convert aligned, frozen audio/video embeddings to a CREMA-D experiment."""
import numpy as np
import sys
from pathlib import Path

def convert(src,dest,seed):
    with np.load(src,allow_pickle=False) as d:
        names=[Path(str(v)).stem for v in d['names']]
        a,v=d['audio'],d['video']
    assert len(set(names))==len(names)==len(a)==len(v)
    actor,sentence,emotion,_=map(np.array,zip(*(n.split('_') for n in names)))
    labels=['ANG','DIS','FEA','HAP','NEU','SAD']
    y=np.array([labels.index(e) for e in emotion])
    rng=np.random.default_rng(seed)
    actors=rng.permutation(np.unique(actor))
    phrases=rng.permutation(np.unique(sentence))
    assert len(phrases)==12 and len(actors)>=6
    heldout=np.isin(actor,actors[int(.75*len(actors)):])
    split=np.select([np.isin(sentence,phrases[:6]),np.isin(sentence,phrases[6:9])],[0,1],default=2)
    order=rng.permutation(len(y))
    fields=dict(x0=a,x1=v,client=actor,y=y,split=split,heldout=heldout)
    np.savez_compressed(dest,**{k:x[order] for k,x in fields.items()})
    print(len(actors),'actors;',len(y),'clips. Query phrases:',phrases[9:])
if __name__=='__main__':
    convert(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 42)
