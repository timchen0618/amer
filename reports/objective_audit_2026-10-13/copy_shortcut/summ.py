import pandas as pd, glob, os, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
D='/scratch/hc3337/projects/autoregressive/reports/train_log_csv'
bins=[0,100,250,500,750,1000,1250,1500,2000,2500]
for f in sorted(glob.glob(D+'/*.csv')):
    n=os.path.basename(f)[:-4].replace('clean_v3_','')
    df=pd.read_csv(f).sort_values('_step')
    print('\n#####',n, 'max step', df._step.max())
    tcols=[c for c in ['train/sampling_rate','train/loss','train/accuracy','train/accuracy_strict','train/loss_multi','train/loss_single','train/accuracy_single','train/div_penalty','train/align_cos','train/step_0_align_cos','train/step_1_align_cos','train/step_2_align_cos','train/step_4_align_cos','train/align_margin','train/step_0_teacher_cos_sim','train/step_1_teacher_cos_sim','train/step_2_teacher_cos_sim','train/step_4_teacher_cos_sim','train/query_pair_cos','train/gold_pair_cos'] if c in df]
    t=df[df[tcols[0]].notna()] if tcols else df.iloc[:0]
    if len(t):
        t=t.assign(b=pd.cut(t._step,bins))
        g=t.groupby('b',observed=True)[tcols].mean()
        g.columns=[c.replace('train/','').replace('_teacher_cos_sim','_tch').replace('_align_cos','_al').replace('sampling_rate','sr').replace('accuracy','acc') for c in g.columns]
        print(g.round(3).to_string())
    ecols=[c for c in ['eval_mrr','eval_acc','eval_align_cos','eval_step_0_align_cos','eval_step_1_align_cos','eval_step_2_align_cos','eval_step_4_align_cos','eval_align_margin','eval_query_pair_cos','eval_gold_pair_cos','eval_repeat_pct','eval_same_top1_pct','eval_step_0_acc','eval_step_1_acc','eval_step_2_acc','eval_step_4_acc'] if c in df]
    e=df[df['eval_mrr'].notna()][['_step']+ecols]
    e.columns=[c.replace('eval_','').replace('_align_cos','_al') for c in e.columns]
    print(e.round(3).to_string(index=False))
