import pandas as pd
import numpy as np
from pathlib import Path
rows=[]
for task in ['crema','har']:
    root=Path('results')/task
    data=pd.read_csv(root/'combined.csv')
    donors=pd.read_csv(root/'donors.csv')
    logs=pd.read_csv(root/'rounds.csv')
    assert len(data)==(360 if task=='crema' else 270)
    assert len(logs)==(600 if task=='crema' else 200)
    assert data.support.eq(12).all() and np.isfinite(data.select_dtypes('number')).all().all()
    assert np.allclose(data.loc[data.state=='missing','base'],data.loc[data.state=='missing','single'])
    keys=['mode','seed','fold','person','state']
    assert not data.duplicated(keys).any()
    assert not (donors.person==donors.donor).any()
    assert not donors.duplicated(keys+['donor']).any()
    chosen=donors.loc[donors.groupby(keys).cal.idxmin()]
    aligned=chosen.merge(data,on=keys)
    assert (aligned.donor==aligned.context_id).all()
    assert np.allclose(aligned.query_x,aligned.context)
    for (mode,state),g in data.groupby(['mode','state']):
        pairs=[('gate','base'),('context','pooled'),('context','static'),('context','base')]
        if task=='crema':
            pairs += [('context6','pooled6'),('soft','base'),('soft','gate'),('gate','fixed_half'),('soft','fixed_half'),('gate_acc','base_acc')]
        for a,b in pairs:
            diff=(g[a]-g[b]).groupby(g.person).mean().to_numpy()
            low,high=np.quantile(np.random.default_rng(44).choice(diff,(10000,len(diff))).mean(1),[.025,.975])
            leave=(diff.sum()-diff)/(len(diff)-1)
            rows.append(dict(dataset=task,mode=mode,state=state,A=a,B=b,valueA=g[a].mean(),valueB=g[b].mean(),
                 delta=diff.mean(),lo=low,hi=high,leave_one_min=leave.min(),leave_one_max=leave.max(),
                 lower=sum(diff< -1e-9),tie=sum(abs(diff)<=1e-9),higher=sum(diff>1e-9)))
df=pd.DataFrame(rows)
df.to_csv('results/contrasts.csv',index=False)
print(df[(df.dataset=='crema')&(df['mode']=='partial')&(df.state!='noise')][['state','A','B','valueA','valueB','delta','lo','hi','leave_one_min','leave_one_max']].round(5).to_string(index=False))
