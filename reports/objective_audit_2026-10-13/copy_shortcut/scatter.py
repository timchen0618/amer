import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams['axes.prop_cycle']=plt.cycler(color=plt.cm.tab20.colors)
O='/scratch/hc3337/tmp/claude-3633913/-scratch-hc3337-projects-autoregressive/98fb48ab-2097-4442-af90-47d3b4077fe0/scratchpad/agentA/'
G=pd.read_csv(O+'gap_table.csv')
fig,ax=plt.subplots(1,2,figsize=(13,5))
for n,g in G.groupby('run'):
    ax[0].scatter(1-g.sr,g.excess,label=n,s=14); ax[1].scatter(1-g.sr,g.copyidx,label=n,s=14)
x=1-G.sr; m=np.polyfit(x,G.excess,1); print('excess fit slope,intercept',m,'corr',np.corrcoef(x,G.excess)[0,1])
sub=G[G.run!='hps']; print('copyidx corr (no hps)',np.corrcoef(1-sub.sr,sub.copyidx)[0,1])
ax[0].set(xlabel='teacher-forcing prob (1 - sampling_rate)',ylabel='excess train-eval align gap (steps1-4 minus step0)')
ax[1].set(xlabel='teacher-forcing prob (1 - sampling_rate)',ylabel='copy index = tch_cos(steps1-4) - tch_cos(step0)')
for a in ax: a.legend(fontsize=7); a.axhline(0,c='k',lw=.5)
plt.tight_layout(); plt.savefig(O+'excess_gap_vs_tf.png',dpi=110)
