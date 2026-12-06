import pandas as pd
D='/scratch/hc3337/projects/autoregressive/reports/train_log_csv/clean_v3_'
for n in ['abl_qampari_multi','abl_qampari_masked','abl_qampari_fullsamp','abl2_qampari_C_multi','abl_qampari_hps']:
    df=pd.read_csv(D+n+'.csv'); t=df[df['train/loss'].notna()]
    for lo,hi in [(100,750),(2250,2500)]:
        w=t[(t._step>lo)&(t._step<=hi)]
        print(n,lo,hi,' tch:',' '.join(f"{w[f'train/step_{j}_teacher_cos_sim'].mean():.3f}" for j in range(8)),' al:',' '.join(f"{w[f'train/step_{j}_align_cos'].mean():.3f}" for j in range(8)))
