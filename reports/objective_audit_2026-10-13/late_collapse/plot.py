import glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = "/scratch/hc3337/projects/autoregressive/reports/train_log_csv"
OUT = os.path.dirname(os.path.abspath(__file__))
runs = {}
for f in sorted(glob.glob(f"{D}/*.csv")):
    n = os.path.basename(f)[:-4].replace("clean_v3_abl2_qampari_", "").replace("clean_v3_abl_qampari_", "")
    runs[n] = pd.read_csv(f).sort_values("_step")
SAT = {"sat25": .25, "sat50": .5}
def sr(n, s): return 1.0 if n == "fullsamp" else min(1.0, s / (SAT.get(n, 1.0) * 2500))
STY = {"single": ("k", "-"), "multi": ("C0", "-"), "sat50": ("C1", "-"), "sat25": ("C3", "-"), "fullsamp": ("C4", "-"),
       "multi_lr3e-5": ("C0", "--"), "hps": ("C2", "-"), "masked": ("C5", "-"), "masked_div2": ("C5", "--"),
       "C_multi": ("C7", "-"), "C_single": ("C7", ":"), "single_lr3e-5": ("k", "--")}
def ev(n, c):
    df = runs[n]; e = df[df[c].notna()] if c in df else None
    return e
def tr(n, c, w=4):
    df = runs[n]
    if c not in df: return None, None
    t = df[df[c].notna()]
    return t._step.values, t[c].rolling(w, min_periods=1).mean().values

fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
for n, (col, ls) in STY.items():
    e = ev(n, "eval_mrr")
    ax[0, 0].plot(e._step, e.eval_mrr, color=col, ls=ls, marker=".", label=n)
    if n not in ("single", "C_single", "single_lr3e-5"):
        ax[0, 1].plot([sr(n, s) + (0.003 * list(STY).index(n)) for s in e._step], e.eval_mrr, color=col, ls=ls, marker=".", label=n)
        if "eval_gold_pair_cos" in e:
            ax[0, 2].plot(e._step, e.eval_gold_pair_cos, color=col, ls=ls, marker=".", label=n)
    for a, c in ((ax[1, 0], "train/loss"), (ax[1, 1], "train/align_margin"), (ax[1, 2], "train/gold_pair_cos")):
        x, y = tr(n, c)
        if x is not None: a.plot(x, y, color=col, ls=ls, label=n)
ax[0, 0].set_title("dev eval_mrr (multi runs: output 0 / question embedding only)")
ax[0, 1].set_title("dev eval_mrr vs sampling_rate (points at sr=1 stacked = time after saturation)")
ax[0, 2].set_title("eval_gold_pair_cos (trained doc space)")
ax[1, 0].set_title("train/loss (rolling 4 = 100 steps)"); ax[1, 0].set_ylim(0, 2.3)
ax[1, 1].set_title("train/align_margin"); ax[1, 2].set_title("train/gold_pair_cos")
for a in ax.flat: a.grid(alpha=.3)
for a in ax[:, :].flat: a.set_xlabel("step")
ax[0, 1].set_xlabel("sampling_rate")
ax[0, 0].legend(fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/collapse_overview.png", dpi=110)

# Figure 2: output-0 generalization gap and step0 vs step1 accuracy
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
for n, (col, ls) in STY.items():
    df = runs[n]
    e = df[df.eval_mrr.notna()]
    t = df[df["train/loss"].notna()].copy()
    c = "train/step_0_align_cos"
    if c in t and "eval_step_0_align_cos" in e:
        tb = t.set_index("_step")[c].rolling(4, min_periods=1).mean()
        gap = [tb.loc[:s].iloc[-1] - v if s > 0 else np.nan for s, v in zip(e._step, e.eval_step_0_align_cos)]
        ax[0].plot(e._step, gap, color=col, ls=ls, marker=".", label=n)
    if "eval_step_1_acc" in e:
        ax[1].plot(e._step, e.eval_step_0_acc, color=col, ls=ls, marker=".", label=n)
        ax[2].plot(e._step, e.eval_same_top1_pct, color=col, ls=ls, marker=".", label=n)
ax[0].set_title("output-0 align_cos gap: train(last 100 steps) - eval")
ax[1].set_title("eval_step_0_acc (= eval_acc)"); ax[2].set_title("eval_same_top1_pct (all k outputs same top-1)")
for a in ax: a.grid(alpha=.3); a.set_xlabel("step")
ax[0].legend(fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/output0_gap.png", dpi=110)

# summary table
rows = []
for n in runs:
    e = runs[n][runs[n].eval_mrr.notna()]
    e = e[e._step > 0]
    pk = e.loc[e.eval_mrr.idxmax()]
    last = e.iloc[-1]
    gp = lambda r: r.get("eval_gold_pair_cos", np.nan)
    rows.append(dict(run=n, peak_step=int(pk._step), peak_sr=round(sr(n, pk._step), 2), peak_mrr=pk.eval_mrr, end_mrr=last.eval_mrr,
                     drop_mrr_pts=100 * (pk.eval_mrr - last.eval_mrr), peak_acc=pk.eval_acc, end_acc=last.eval_acc,
                     gpc_peak=gp(pk), gpc_end=gp(last)))
s = pd.DataFrame(rows).sort_values("drop_mrr_pts", ascending=False)
print(s.round(3).to_string(index=False))
m = s.dropna()
m = m[~m.run.str.startswith("C_")]
print("pearson(drop_mrr, gpc drop) over joint multi runs:", np.corrcoef(m.drop_mrr_pts, m.gpc_peak - m.gpc_end)[0, 1], "n=", len(m))
print("pearson(drop_mrr, gpc_end):", np.corrcoef(m.drop_mrr_pts, m.gpc_end)[0, 1])
