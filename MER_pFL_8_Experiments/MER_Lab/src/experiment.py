import itertools
import numpy as np
from .core import (fit,fedavg,pairs,prior,policies,context,meta_fit,ratio,
                   softmax,prototype,reliability,weighted)

def prepare(data,seed):
    c,y,s=[data[k] for k in ('client','y','split')]
    if not (c.ndim==1 and c.shape==s.shape==y.shape and np.isin(s,[0,1,2]).all()
            and y.dtype.kind in 'iu' and y.min()==0 and y.max()<1000):
        raise ValueError('Expected aligned vectors client, y (integer from 0), split (0/1/2)')
    X=[]
    for j in range(sum(k.startswith('x') and k[1:].isdigit() for k in data)):
        x=np.asarray(data[f'x{j}'],float)
        if x.ndim!=2 or len(x)!=len(y) or not np.isfinite(x).all():
            raise ValueError('Invalid features')
        X.append(np.c_[x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8),np.ones(len(x))])
    if not 2<=len(X)<=4:
        raise ValueError('Supply 2 to 4 aligned modalities')
    rng=np.random.default_rng(seed)
    ids=rng.permutation(np.unique(c))
    if 'heldout' in data:
        h=data['heldout']
        if h.shape!=c.shape or not np.isin(h,[0,1]).all() or any(len(np.unique(h[c==i]))!=1 for i in ids):
            raise ValueError('One heldout role per client required')
        src,test=[ids[np.isin(ids,c[h==v])] for v in (0,1)]
    else:
        src,test=np.split(ids,[int(.75*len(ids))])
    if len(src)<3 or len(test)<1:
        raise ValueError('Need >=3 source and >=1 test clients')
    train,aux=np.split(src,[len(src)-max(2,len(src)//4)])
    return X,np.eye(int(y.max())+1)[y],c,s,train,aux,test

def evaluate(data,args,seed):
    X,Y,c,s,train,aux,test=prepare(data,seed)
    masks=[m for k in range(1,len(X)+1) for m in itertools.combinations(range(len(X)),k)]
    def indices(i,j):
        idx=np.flatnonzero((c==i)&(s==j))
        if not len(idx):
            raise ValueError(f'Missing split {j} for {i}')
        return idx
    groups=[indices(i,0) for i in train]
    if (Y[np.concatenate(groups)].sum(0)==0).any():
        raise ValueError('A class is absent from FedAvg training')
    W=fedavg(X,Y,groups,args.rounds,args.lr)
    def adapt(i):
        h=indices(i,0)[:args.k or None]
        r=indices(i,1)[:args.cal or None]
        if len(r)<2:
            raise ValueError('Need >=2 calibration labels per speaker')
        q=indices(i,2)
        V=fit(X,Y,h,W,args.steps,args.lr,args.prox)
        g,_,a,b=pairs(X,Y,r,W,V,masks)
        return h,r,q,V,a,b,context(a,b,g,Y[r],masks)
    stats,features,targets=[],[],[]
    for i in aux:
        h,r,q,V,a,b,f=adapt(i)
        stats.append(2*b-a)
        features.append(f)
        _,_,aq,bq=pairs(X,Y,q,W,V,masks)
        targets.append(ratio(aq.mean(1),bq.mean(1)))
    ref=prior(stats)
    meta=meta_fit(features,targets)
    rng=np.random.default_rng(seed+10000)
    for i in test:
        h,r,q,V,a,b,f=adapt(i)
        rules=policies(a,b,ref,args.risk)
        rules['MetaGate']=meta(f)
        full=fit(X,Y,np.r_[h,r],W,args.steps,args.lr,args.prox)
        gc=np.stack([softmax(x[r]@w) for x,w in zip(X,W)])
        Q=[x[q].copy() for x in X]
        if args.scenario!='clean':
            # Perturb normalized modality 0. Keep the bias column unchanged.
            start=0 if args.scenario=='noise' else len(q)//2
            z=Q[0][start:,:-1]
            z+=rng.normal(size=z.shape)*args.noise/np.sqrt(z.shape[1])
            z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)
        def heads(weights):
            return np.stack([softmax(x@w) for x,w in zip(Q,weights)])
        G,L,F=map(heads,[W,V,full])
        P=prototype([np.vstack((x[h],z)) for x,z in zip(X,Q)],
                    Y[h],np.arange(len(h)),np.arange(len(h),len(h)+len(q)),W)
        static,dynamic=reliability(gc,Y[r],G)
        for j,m in enumerate(masks):
            idx=list(m)
            g,l=G[idx].mean(0),L[idx].mean(0)
            preds={name:g+alpha[j]*(l-g) for name,alpha in rules.items()}
            preds['FullFT']=F[idx].mean(0)
            mix=G[idx]+rules['MaskMix'][j]*(L[idx]-G[idx])
            preds['Quality']=weighted(mix,static[idx])
            preds['Drift']=weighted(mix,dynamic[idx])
            preds['Proto']=.5*g+.5*P[idx].mean(0)
            # Query labels of target clients first enter here.
            y=Y[q]
            base=((g-y)**2).sum(1).mean()
            for name,p in preds.items():
                loss=((p-y)**2).sum(1)
                cm=y.T@np.eye(Y.shape[1])[p.argmax(1)]
                den=cm.sum(1)+cm.sum(0)
                delta=loss.mean()-base
                yield dict(seed=seed,client=i,mask='+'.join(map(str,m)),method=name,
                           support=len(h),cal=len(r),query=len(q),
                           alpha=rules[name][j] if name in rules else '',
                           brier=loss.mean(),delta=delta,harm=int(delta>1e-10),
                           late_brier=loss[len(q)//2:].mean(),
                           accuracy=cm.trace()/len(q),
                           macro_f1=(2*cm.diagonal()[den>0]/den[den>0]).mean())
