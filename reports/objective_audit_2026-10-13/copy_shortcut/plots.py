import pandas as pd, glob, os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['axes.prop_cycle']=plt.cycler(color=plt.cm.tab20.colors)
D='/scratch/hc3337/projects/autoregressive/reports/train_log_csv'
O='/scratch/hc3337/tmp/claude-3633913/-scratch-hc3337-projects-autoregressive/98fb48ab-2097-4442-af90-47d3b4077fe0/scratchpad/agentA/'
runs={}
for f in sorted(glob.glob(D+'/*.csv')):
    n=os.path.basename(f)[:-4].replace('clean_v3_','').replace('abl2_qampari_','').replace('abl_qampari_','')
    df=pd.read_csv(f).sort_values('_step')
    if 'train/sampling_rate' in df: runs[n]=df
def tr(df,cols):
    t=df[df['train/loss'].notna()].copy()
    return t
J=['1','2','3','4']
fig,ax=plt.subplots(2,2,figsize=(14,10))
rows=[]
for n,df in runs.items():
    t=tr(df,None)
    t['copyidx']=t[[f'train/step_{j}_teacher_cos_sim' for j in J]].mean(1)-t['train/step_0_teacher_cos_sim']
    t['al_j']=t[[f'train/step_{j}_align_cos' for j in J]].mean(1)
    sm=t.rolling(8,min_periods=1).mean(numeric_only=True)
    ax[0,1].plot(sm['train/sampling_rate'] if n not in('fullsamp',) else sm['_step']/2500, sm['copyidx'],label=n)
    ax[1,1].plot(sm['_step'], sm['train/loss'],label=n)
    e=df[df['eval_mrr'].notna()]
    ax[0,0].plot(e['_step'],e['eval_repeat_pct'],marker='o',ms=3,label=n)
    # excess gap at eval steps
    for _,r in e.iterrows():
        s=r['_step']
        if s==0: continue
        w=t[(t._step>s-60)&(t._step<=s+60)]
        tj=w['al_j'].mean(); t0=w['train/step_0_align_cos'].mean()
        ej=np.nanmean([r[f'eval_step_{j}_align_cos'] for j in J]); e0=r['eval_step_0_align_cos']
        rows.append(dict(run=n,step=s,sr=w['train/sampling_rate'].mean(),gap_j=tj-ej,gap_0=t0-e0,excess=(tj-ej)-(t0-e0),repeat=r['eval_repeat_pct'],same=r['eval_same_top1_pct'],qq=r['eval_query_pair_cos'],mrr=r['eval_mrr'],copyidx=w['copyidx'].mean(),loss=w['train/loss'].mean()))
G=pd.DataFrame(rows)
for n,g in G.groupby('run'):
    ax[1,0].plot(g['step'],g['excess'],marker='o',ms=3,label=n)
ax[0,0].set(title='eval_repeat_pct (free-running) vs step',xlabel='step')
ax[0,1].set(title='copy index: mean train step_{1..4}_teacher_cos - step_0_teacher_cos\n(x = sampling rate; fullsamp plotted vs step/2500)',xlabel='sampling rate'); ax[0,1].axhline(0,c='k',lw=.5)
ax[1,0].set(title='excess train-eval gap: (train-eval align, steps1-4) - (train-eval align, step0)',xlabel='step'); ax[1,0].axhline(0,c='k',lw=.5)
ax[1,1].set(title='train/loss (rolling)',xlabel='step',ylim=(0,2.5))
for a in ax.flat: a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(O+'copy_diagnostics.png',dpi=110)
pd.set_option('display.width',250)
print(G.round(3).to_string(index=False))
G.to_csv(O+'gap_table.csv',index=False)
