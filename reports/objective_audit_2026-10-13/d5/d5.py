import glob, os, pandas as pd, numpy as np
R="/scratch/hc3337/projects/autoregressive/reports/train_log_csv"
rows=[]
for f in sorted(glob.glob(f"{R}/*.csv")):
    run=os.path.basename(f)[:-4].replace("clean_v3_abl2_qampari_","").replace("clean_v3_abl_qampari_","")
    df=pd.read_csv(f)
    if "eval_align_margin" not in df or "train/align_margin" not in df: continue
    ev=df[["_step","eval_align_margin","eval_align_cos"]].dropna()
    tr=df[["_step","train/align_margin","train/align_cos","train/sampling_rate"]].dropna()
    for _,e in ev.iterrows():
        s=e["_step"]; w=tr[(tr["_step"]>s-125)&(tr["_step"]<=s)]   # train window = the 125 steps before the eval
        if len(w)==0: continue
        rows.append(dict(run=run,step=int(s),sr=w["train/sampling_rate"].mean(),
            gap_margin=w["train/align_margin"].mean()-e["eval_align_margin"],
            gap_align=w["train/align_cos"].mean()-e["eval_align_cos"]))
d=pd.DataFrame(rows)
pd.set_option("display.width",250)
piv=d.pivot_table(index="run",columns="step",values="gap_margin").round(3)
print("train - eval align_margin (train window = 125 steps before each eval)"); print(piv.to_string())
piv2=d.pivot_table(index="run",columns="step",values="sr").round(2)
print("\nsampling rate"); print(piv2.to_string())
d.to_csv(os.path.join(os.path.dirname(__file__),"d5_margin_gap.csv"),index=False)
