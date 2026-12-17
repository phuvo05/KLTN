"""Federated late fusion. Python >=3.10 and NumPy only."""

import numpy as np

def softmax(z):
    e = np.exp(z-z.max(axis=1, keepdims=True))
    return e/e.sum(axis=1, keepdims=True)

def synthetic(seed,mods=2):
    rng=np.random.default_rng(seed)
    centers=rng.normal(size=(mods,4,12))
    rows=[]
    for i in range(32):
        y=rng.integers(4,size=112)
        noise=rng.uniform(.55,2.3,mods)
        x=[centers[m,y]+rng.normal(size=12)*.65+
           rng.normal(size=(112,12))*noise[m] for m in range(mods)]
        rows.append([*x,y,np.full(len(y),i),np.repeat([0,1,2],[48,32,32])])
    return dict(zip([*(f"x{i}" for i in range(mods)),"y",'client','split'],map(np.concatenate,zip(*rows))))

def fit(X,Y,idx,start,steps,lr,prox=0):
    out=[]
    for x,w0 in zip(X,start):
        w=w0.copy()
        a=x[idx]
        for _ in range(steps):
            w-=lr*(a.T@(softmax(a@w)-Y[idx])/len(idx)+prox*(w-w0))
        out.append(w)
    return out

def fedavg(X,Y,groups,rounds,lr):
    W=[np.zeros((x.shape[1],Y.shape[1])) for x in X]
    for _ in range(rounds):
        clients=[fit(X,Y,g,W,2,lr) for g in groups]
        W=[np.average(ws,axis=0,weights=list(map(len,groups))) for ws in zip(*clients)]
    return W

def pairs(X,Y,idx,W,V,masks):
    def pred(weights):
        p=np.stack([softmax(x[idx]@w) for x,w in zip(X,weights)])
        return np.stack([p[list(m)].mean(0) for m in masks])
    g=pred(W)
    d=pred(V)-g
    # Per-example Brier gain at mixing weight t is 2*b*t - a*t**2.
    a=(d*d).sum(-1)
    b=((Y[idx]-g)*d).sum(-1)
    return g,d,a,b

def ratio(a,b):
    return np.clip(b/np.maximum(a,1e-12),0,1)

def prior(stats):
    # Method-of-moments random effects on full-personalization gain.
    U=np.stack([z.mean(1) for z in stats])
    S=np.stack([z.var(1,ddof=1)/z.shape[1] for z in stats])
    noise=np.mean([np.cov(z)/z.shape[1] for z in stats],axis=0)
    vals,vecs=np.linalg.eigh(np.cov(U.T)-noise)
    between=(vecs*np.maximum(vals,0))@vecs.T
    return U.mean(0),np.maximum(0,U.var(0,ddof=1)-S.mean(0)),between

def policies(a,b,ref,risk=1.0):
    u=2*b-a
    mu,tau2,T=ref
    v=u.var(1,ddof=1)/u.shape[1]
    weight=tau2/(tau2+v+1e-12)
    post=weight*u.mean(1)+(1-weight)*mu
    # Respect the correlation induced by masking the SAME calibration clips.
    R=np.cov(u)/u.shape[1]
    joint=mu+T@np.linalg.solve(T+R+1e-8*np.eye(len(T)),u.mean(1)-mu)
    # E04: posterior standard deviation penalty, NOT a coverage guarantee.
    cov=T-T@np.linalg.solve(T+R+1e-8*np.eye(len(T)),T)
    lower=joint-risk*np.sqrt(np.maximum(0,np.diag(cov)))
    A,B=a.mean(1),b.mean(1)
    grid=np.linspace(0,1,101)
    gain=2*B[:,None]*grid-A[:,None]*grid**2
    robust=grid[gain.min(0).argmax()]
    return dict(FedAvg=np.zeros_like(A),LocalFT=np.ones_like(A),
                SharedMix=np.full_like(A,ratio(A.mean(),B.mean())),
                MaskMix=ratio(A,B),EB=ratio(A,(post+A)/2),
                SafeBayes=ratio(A,(lower+A)/2),JointEB=ratio(A,(joint+A)/2),WorstMask=np.full_like(A,robust))


def context(a,b,g,y,masks):
    """E05: one descriptor per mask. All inputs from calibration only."""
    err=((g-y)**2).sum(-1).mean(1)
    return np.column_stack([np.ones(len(masks)),list(map(len,masks)),err,
                            g.max(-1).mean(1),a.mean(1),b.mean(1),
                            (2*b-a).std(1)])

def meta_fit(features,targets):
    # Prior speakers' independent validation split supplies regression targets.
    x=np.vstack(features)
    mean=x.mean(0)
    mean[0]=0
    scale=np.maximum(x.std(0),1e-5)
    scale[0]=1
    z=(x-mean)/scale
    w=np.linalg.solve(z.T@z+np.diag([0]+[5]*(z.shape[1]-1)),z.T@np.concatenate(targets))
    return lambda f: np.clip(((f-mean)/scale)@w,0,1)

def prototype(X,Y,support,q,W):
    """E07: local class centroids with a global direction as pseudo-observation."""
    out=[]
    for x,w in zip(X,W):
        prior_w=w[:-1]/np.maximum(np.linalg.norm(w[:-1],axis=0),1e-8)
        v=x[support,:-1].T@Y[support]+3*prior_w
        v/=np.maximum(np.linalg.norm(v,axis=0),1e-8)
        out.append(softmax(4*x[q,:-1]@v+w[-1]))
    return np.stack(out)

def weighted(p,score):
    weights=softmax(score.T).T
    return (weights[...,None]*p).sum(0)

def reliability(g_cal,y_cal,g_query):
    # E06: estimate global head reliability on calibration.
    err=((g_cal-y_cal)**2).sum(-1).mean(1)
    static=np.broadcast_to(-6*err[:,None],g_query.shape[:2])
    # E08: update weights from previous unlabeled predictions only.
    dynamic=static.copy()
    ref=g_cal.max(-1).mean(1)
    state=ref.copy()
    for k in range(g_query.shape[1]):
        dynamic[:,k]+=10*(state-ref)
        state=.7*state+.3*g_query[:,k].max(-1)
    return static,dynamic
