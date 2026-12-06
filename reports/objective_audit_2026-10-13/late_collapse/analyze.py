import glob, os, sys
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
D = "/scratch/hc3337/projects/autoregressive/reports/train_log_csv"
runs = {}
for f in sorted(glob.glob(f"{D}/*.csv")):
    n = os.path.basename(f)[:-4].replace("clean_v3_abl2_qampari_", "").replace("clean_v3_abl_qampari_", "")
    runs[n] = pd.read_csv(f).sort_values("_step")

def sr(name, step):
    if name == "fullsamp": return 1.0
    frac = {"sat25": .25, "sat50": .5}.get(name, 1.0)
    return min(1.0, step / (frac * 2500))

ecols = ["eval_mrr", "eval_acc", "eval_step_0_acc", "eval_step_1_acc", "eval_step_2_acc", "eval_align_cos", "eval_step_0_align_cos",
         "eval_align_margin", "eval_gold_pair_cos", "eval_gold_neg_cos", "eval_gold_cohesion", "eval_query_pair_cos", "eval_same_top1_pct", "eval_repeat_pct"]
tcols = ["train/loss", "train/sampling_rate", "train/align_cos", "train/step_0_align_cos", "train/step_1_align_cos", "train/align_margin",
         "train/gold_pair_cos", "train/gold_neg_cos", "train/gold_cohesion", "train/query_pair_cos", "train/step_1_teacher_cos_sim",
         "train/accuracy", "train/stdq", "train/stdk"]
for n, df in runs.items():
    print("=" * 30, n, "rows", len(df), "max step", df._step.max())
    e = df[df["eval_mrr"].notna()][["_step"] + [c for c in ecols if c in df]].copy()
    e.insert(1, "sr", [sr(n, s) for s in e._step])
    print(e.round(3).to_string(index=False))
    t = df[df["train/loss"].notna()][["_step"] + [c for c in tcols if c in df]].copy()
    # bin into 250-step windows (mean)
    t["bin"] = ((t._step - 1) // 250 + 1) * 250
    print(t.drop(columns="_step").groupby("bin").mean().round(3).to_string())
    print("other cols:", [c for c in df.columns if c.startswith("train/") and c not in tcols and "step_" not in c])
