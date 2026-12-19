"""PFLlib-based pilot. Run from the directory containing this file."""
import os,sys,copy,csv,random,argparse
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
import torch
import numpy as np
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from scipy.stats import kendalltau
from flcore.servers.serverbase import Server
from flcore.clients.clientavg import clientAVG
torch.set_num_threads(1)

def save(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

class Head(nn.Module):
    def __init__(self,da,db,k):
        super().__init__()
        self.da=da
        self.first=nn.Linear(da,k,bias=False)
        self.second=nn.Linear(db,k,bias=False)
        nn.init.zeros_(self.first.weight);nn.init.zeros_(self.second.weight)
    def forward(self,x):
        a=self.first(x[:,:self.da])
        b=self.second(x[:,self.da:])
        if self.training:
            u=torch.rand(len(x),1)
            return a*(u>=.15)+b*(u<.85)
        return a+b

class User(clientAVG):
    def load_train_data(self,batch_size=None):
        return DataLoader(self.samples,batch_size=self.batch_size,shuffle=True,drop_last=False)

def train(x,y,c,train_idx,da,seed,fold,mode,rounds,logs):
    ids=np.unique(c[train_idx])
    online=mode=='partial'
    args=SimpleNamespace(device='cpu',dataset='pilot',num_classes=int(y.max()+1),global_rounds=rounds,
        local_epochs=2,batch_size=32,local_learning_rate=.035,model=Head(da,x.shape[1]-da,int(y.max()+1)),
        num_clients=len(ids),join_ratio=.75 if online else 1.,random_join_ratio=False,few_shot=0,
        algorithm='FedAvg',time_select=False,goal='pilot',time_threthold=float('inf'),save_folder_name='',
        top_cnt=5,auto_break=False,eval_gap=1,client_drop_rate=.15 if online else 0.,
        train_slow_rate=0,send_slow_rate=0,dlg_eval=False,dlg_gap=1,batch_num_per_client=1,
        num_new_clients=0,fine_tuning_epoch_new=0,learning_rate_decay=False,learning_rate_decay_gamma=1.)
    server=Server(args,seed)
    for i in ids:
        ix=np.flatnonzero(train_idx&(c==i))
        client=User(args,int(i),len(ix),0,train_slow=False,send_slow=False)
        client.samples=TensorDataset(torch.tensor(x[ix],dtype=torch.float32),torch.tensor(y[ix],dtype=torch.long))
        server.clients.append(client)
    random.seed(seed+100*fold);np.random.seed(seed+100*fold);torch.manual_seed(seed+100*fold)
    size=sum(p.numel()*p.element_size() for p in args.model.parameters())
    for t in range(rounds):
        server.selected_clients=server.select_clients()
        server.send_models()
        for client in server.selected_clients:client.train()
        server.receive_models()
        assert abs(sum(server.uploaded_weights)-1)<1e-7
        logs.append(dict(seed=seed,fold=fold,mode=mode,round=t+1,
             selected=' '.join(str(u.id) for u in server.selected_clients),
             uploaded=' '.join(map(str,server.uploaded_ids)),down_bytes=size*len(ids),
             up_bytes=size*len(server.uploaded_ids)))
        if t==rounds-1:
            before=copy.deepcopy(server.global_model)
            donors={i:copy.deepcopy(m) for i,m in zip(server.uploaded_ids,server.uploaded_models)}
        server.aggregate_parameters()
    return before,donors,server.global_model

def partition(d,kind,fold):
    c=d['sid']
    if kind=='har':return d['split']
    users=np.unique(c)
    test=np.isin(c,np.array_split(users,3)[fold])
    support=np.isin(d['phrase'],['DFA','IOM','ITH','IWW'])
    return np.where(test,np.where(support,1,2),0)

def standard(z,tr):
    return np.clip((z-z[tr].mean(0))/np.maximum(z[tr].std(0),1e-6),-4,4)

def pred(net,x,da):
    return x[:,:da]@net.first.weight.detach().numpy().T,x[:,da:]@net.second.weight.detach().numpy().T

def metrics(logits,y):
    z=logits-logits.max(-1,keepdims=True)
    p=np.exp(z);p/=p.sum(-1,keepdims=True)
    loss=((p-np.eye(p.shape[-1])[y])**2).sum(-1)
    hit=p.argmax(-1)==y
    return loss,hit

def run(kind,mode,d,seed,fold,rounds,logs,scores,details):
    sp=partition(d,kind,fold);tr=sp==0;c=d['sid'];y=d['y']
    a=standard(d['a'],tr);b=standard(d['b'],tr)
    x=np.c_[a,b];da=a.shape[1]
    base,donors,avg=train(x,y,c,tr,da,seed,fold,mode,rounds,logs)
    ids=list(donors)
    assert not set(ids)&set(c[sp>0])
    for person in np.unique(c[sp>0]):
        h=np.flatnonzero((sp==1)&(c==person))
        q=np.flatnonzero((sp==2)&(c==person))
        assert len(h)==12 and len(q)>0 and not np.intersect1d(h,q).size
        ix=np.r_[h,q];u=x[ix];labels=y[ix];n=len(h)
        rng=np.random.default_rng(10000+int(person)+seed*100000)
        noisy=u.copy()
        noisy[:,da:]=.5*u[:,da:]+np.sqrt(.75)*rng.normal(size=b[ix].shape)
        # Candidate zero is the unchanged common checkpoint. Swap ONLY the first channel.
        candidates=np.stack([pred(m,u,da)[0] for m in [base,*donors.values()]])
        results={}
        for state,v in [('both',u),('noise',noisy),('missing',u)]:
            second=pred(base,v,da)[1] if state!='missing' else 0
            loss,hit=metrics(candidates+second,labels)
            results[state]=(loss,hit)
        pooled=np.mean([v[0][:,:n].mean(1) for v in results.values()],axis=0).argmin()
        static=results['both'][0][:,:n].mean(1).argmin()
        clean=results['both'][0][:,n:].mean(1)
        order=rng.permutation(len(q))
        def winner(loss):return 1+loss[1:].argmin()
        for state,(loss,hit) in results.items():
            cal=loss[:,:n].mean(1);risk=loss[:,n:].mean(1)
            r=winner(risk);r0=winner(clean)
            tau=kendalltau(clean[1:],risk[1:]).statistic
            v=noisy if state=='noise' else u
            ag,bg=pred(avg,v,da)
            la,ha=metrics(ag+(bg if state!='missing' else 0),labels)
            row=dict(mode=mode,seed=seed,fold=fold,person=person,state=state,support=n,query=len(q),
                     count=len(ids),changed=int(r!=r0),tau=tau,
                     oracle_gain=risk[r0]-risk[r],best_clean=ids[r0-1],best_state=ids[r-1])
            for name,j in dict(base=0,static=static,pooled=pooled,context=cal.argmin(),oracle=r).items():
                row[name]=risk[j];row[name+'_acc']=hit[j,n:].mean()
                row[name+'_id']=([0]+ids)[j]
            if kind=='crema':
                # First two balanced phrases, 6 of 12 labels. Same frozen query and candidate set.
                h6=np.isin(d['phrase'][h],['DFA','IOM'])
                assert h6.sum()==6
                pick6=loss[:,:n][:,h6].mean(1).argmin()
                pool6=np.mean([v0[0][:,:n][:,h6].mean(1) for v0 in results.values()],axis=0).argmin()
                row['context6']=risk[pick6];row['pooled6']=risk[pool6]
                w=np.linspace(0,1,5)
                b2=pred(base,v,da)[1] if state!='missing' else np.zeros_like(candidates[0])
                sl,sh=metrics(candidates[0]+w[:,None,None]*b2,labels)
                j=sl[:,:n].mean(1).argmin()
                row['soft']=sl[j,n:].mean();row['soft_acc']=sh[j,n:].mean()
                row['soft_weight']=w[j]
                row['fixed_half']=sl[2,n:].mean();row['fixed_half_acc']=sh[2,n:].mean()
            row['fedavg']=la[n:].mean();row['fedavg_acc']=ha[n:].mean()
            row['harm']=int(row['context']>row['pooled']+1e-9)
            # Split-query diagnostic only, never used by the deployed selectors.
            half=order[:len(q)//2]+n;other=order[len(q)//2:]+n
            w1=winner(loss[:,half].mean(1))
            w0=winner(results['both'][0][:,half].mean(1))
            row['half_gain']=loss[w0,other].mean()-loss[w1,other].mean()
            row['same_state_flip']=int(w1!=winner(loss[:,other].mean(1)))
            scores.append(row)
            for j,id_ in enumerate([0]+ids):
                details.append(dict(mode=mode,seed=seed,fold=fold,person=person,state=state,
                                    donor=id_,cal=cal[j],query=risk[j],utility=risk[0]-risk[j]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['har','crema'])
    p.add_argument('--seeds',type=int,default=5);p.add_argument('--rounds',type=int,default=20)
    args=p.parse_args()
    with np.load(args.kind+'.npz') as z:d=dict(z)
    out=Path('results')/args.kind;out.mkdir(parents=True,exist_ok=True)
    logs,scores,details=[],[],[]
    for mode in ('partial','full'):
        for seed in range(args.seeds):
            for fold in range(3 if args.kind=='crema' else 1):
                run(args.kind,mode,d,seed,fold,args.rounds,logs,scores,details)
            print(mode,seed,len(scores),flush=True)
    for name,rows in [('rounds',logs),('scores',scores),('donors',details)]:save(out/(name+'.csv'),rows)
