from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
summary=[]
for name in ('crema','har'):
    path=Path('results')/name
    if not (path/'scores.csv').exists():continue
    d=pd.read_csv(path/'scores.csv')
    donors=pd.read_csv(path/'donors.csv')
    idx=['mode','seed','fold','person']
    data=d.merge(donors[donors.donor==0][idx+['state','cal']],on=idx+['state'],validate='one_to_one')
    one=data[data.state=='missing'][idx+['base','base_acc','cal']].rename(columns={'base':'single','base_acc':'single_acc','cal':'single_cal'})
    data=data.merge(one,on=idx,validate='many_to_one')
    data['choose_single']=data.single_cal<data.cal
    data['gate']=np.where(data.choose_single,data.single,data.base)
    data['gate_acc']=np.where(data.choose_single,data.single_acc,data.base_acc)
    data['gate_delta']=data.gate-data.base
    data['context_delta']=data.context-data.pooled
    data['vs_global']=data.context-data.fedavg
    data['decline']=data.context_id==0
    data['switch']=data.context_id!=data.pooled_id
    data['delta_acc']=data.context_acc-data.pooled_acc
    data.to_csv(path/'combined.csv',index=False)
    assert np.isfinite(data.select_dtypes('number')).all().all()
    for (mode,state),g in data.groupby(['mode','state']):
        per=g.groupby('person').mean(numeric_only=True)
        row=dict(dataset=name,mode=mode,state=state,people=len(per),pairs=len(g))
        boot=np.random.default_rng(44).integers(len(per),size=(10000,len(per)))
        for key in ['base','base_acc','single','single_acc','gate','gate_acc','choose_single','changed','tau','same_state_flip','oracle_gain','half_gain','context','context_acc','static','pooled','pooled_acc','fedavg','fedavg_acc','decline','harm','switch','gate_delta','context_delta','vs_global','delta_acc']:
            v=per[key].to_numpy()
            row[key]=v.mean()
            if key in ['gate_delta','context_delta','delta_acc','vs_global','half_gain','changed']:
                row[key+'_lo'],row[key+'_hi']=np.quantile(v[boot].mean(1),[.025,.975])
        summary.append(row)
df=pd.DataFrame(summary)
df.to_csv('results/summary.csv',index=False)
sel=df[df['mode']=='partial']
for cols in ['base base_acc single single_acc gate gate_acc choose_single gate_delta gate_delta_lo gate_delta_hi',
             'changed tau same_state_flip oracle_gain half_gain half_gain_lo half_gain_hi context pooled fedavg context_acc pooled_acc fedavg_acc',
             'switch decline harm context_delta context_delta_lo context_delta_hi vs_global delta_acc']:
    print(sel[['dataset','state']+cols.split()].round(5).to_string(index=False))
print(df[df['mode']=='full'][['dataset','state','changed','context_delta','context_delta_lo','context_delta_hi']].round(5).to_string(index=False))
if len(df)==12:
    fig,ax=plt.subplots(1,2,figsize=(11,4.4),gridspec_kw={'width_ratios':[1,1.4]})
    g=sel[sel.state!='both'].sort_values(['dataset','state'],ascending=[True,False])
    colors=['#12665c','#12665c','#365c99','#365c99']
    y=np.arange(4)
    ax[0].barh(y,g.changed*100,color=colors,height=.48)
    ax[0].set_yticks(y,['CREMA-D · nhiễu video','CREMA-D · mất video','HAR · nhiễu con quay','HAR · mất con quay'])
    ax[0].set_xlim(0,100)
    for i,v in enumerate(g.changed):ax[0].text(v*100+2,i,f'{v:.1%}',va='center')
    ax[0].set_title('Đổi người gửi tốt nhất (%)',loc='left')
    ax[1].axvline(0,color='#64748b',ls='--')
    for i,(_,r) in enumerate(g.iterrows()):
        ax[1].plot([r.context_delta_lo,r.context_delta_hi],[i,i],lw=3,color=colors[i])
        ax[1].scatter([r.context_delta],[i],s=60,color=colors[i])
    ax[1].set_yticks([])
    ax[1].set_title('Δ Brier · Theo ngữ cảnh trừ cố định',loc='left')
    ax[1].set_xlabel('Âm có lợi cho chọn theo ngữ cảnh')
    for a in ax:
        a.set_ylim(3.55,-.55);a.spines[['top','left','right']].set_visible(False)
    fig.suptitle('Đổi hạng trên tập kiểm tra và lợi ích khi chọn bằng 12 nhãn',fontsize=15,fontweight='bold')
    fig.text(.02,.02,'Tham gia một phần  •  5 seed  •  Đoạn thẳng là khoảng bootstrap 95% theo người nhận.',fontsize=10)
    fig.tight_layout(rect=[0,.08,1,.97]);fig.savefig('results/pilot.png',dpi=150)
