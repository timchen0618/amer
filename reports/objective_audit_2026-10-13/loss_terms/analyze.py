import json, os, glob, collections
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
CSV = "/scratch/hc3337/projects/autoregressive/reports/train_log_csv"
DEV = "/scratch/hc3337/projects/autoregressive/data/training/clean_v3/qampari/dev_data.jsonl"
TRAIN = "/scratch/hc3337/projects/autoregressive/data/training/clean_v3_hn/qampari/train_data.jsonl"

runs = {os.path.basename(f)[:-4].replace("clean_v3_abl2_qampari_", "").replace("clean_v3_abl_qampari_", ""): pd.read_csv(f)
        for f in sorted(glob.glob(f"{CSV}/*.csv"))}
print("runs", list(runs))

# gold count distributions
dev_k = [len(json.loads(l)["positive_ctxs"]) for l in open(DEV)]
c = collections.Counter(dev_k); print("DEV n", len(dev_k), "gold counts", sorted(c.items()))
tr = collections.Counter()
with open(TRAIN) as f:
    for i, l in enumerate(f):
        tr[len(json.loads(l)["positive_ctxs"])] += 1
print("TRAIN n", sum(tr.values()), "gold counts", sorted(tr.items()))
n_ge = {j: sum(1 for k in dev_k if k > j) for j in range(25)}
print("dev #queries with k>j:", n_ge)

def ev(df): return df[df["eval_mrr"].notna()].set_index("_step")
def trn(df): return df[df["train/loss"].notna()].set_index("_step")

multi_runs = [r for r in runs if "single" not in r]
J = 23
# --- per-step eval acc, raw vs conditional
rows = []
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for r in multi_runs:
    e = ev(runs[r]); last = e.index.max()
    raw = [e.loc[last].get(f"eval_step_{j}_acc", np.nan) for j in range(J)]
    cond = [raw[j] * len(dev_k) / n_ge[j] if n_ge[j] else np.nan for j in range(J)]
    al = [e.loc[last].get(f"eval_step_{j}_align_cos", np.nan) for j in range(J)]
    axes[0].plot(range(J), raw, marker=".", label=r); axes[1].plot(range(J), cond, marker=".", label=r)
    axes[2].plot(range(J), al, marker=".", label=r)
    rows.append([r] + [round(x, 1) for x in cond[:12]])
    print(r, "final raw", [round(x, 1) for x in raw[:10]])
    print(r, "final cond", [round(x, 1) for x in cond[:14]])
    print(r, "final align", [round(x, 3) for x in al[:14]])
e0 = ev(runs["multi"]).loc[0]
print("step0 (pretrain) raw", [round(e0[f"eval_step_{j}_acc"], 1) for j in range(12)])
print("step0 cond", [round(e0[f"eval_step_{j}_acc"] * 500 / n_ge[j], 1) for j in range(12)])
print("step0 align", [round(e0[f"eval_step_{j}_align_cos"], 3) for j in range(12)])
axes[0].set_title("eval_step_j_acc as logged (final eval)"); axes[1].set_title("re-normalised: acc among queries with k>j")
axes[2].set_title("eval_step_j_align_cos (final)")
for a in axes: a.axvline(7.5, ls="--", c="k"); a.set_xlabel("position j")
axes[1].legend(fontsize=7)
ax2 = axes[0].twinx(); ax2.bar(range(J), [n_ge[j] for j in range(J)], alpha=0.15, color="gray"); ax2.set_ylabel("# dev queries with k>j")
plt.tight_layout(); plt.savefig(f"{OUT}/perstep_eval_final.png", dpi=110); plt.close()

# --- per-step eval cond acc over training for key runs
key = ["multi", "masked", "hps", "fullsamp", "hps_w010", "masked_div2"]
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
for a, r in zip(axes.flat, key):
    e = ev(runs[r])
    for j in range(8):
        a.plot(e.index, e[f"eval_step_{j}_acc"] * 500 / n_ge[j], marker=".", label=f"j={j}")
    a.set_title(f"{r}: eval step_j acc | k>j"); a.set_ylim(0, 100)
axes[0, 0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/perstep_eval_over_training.png", dpi=110); plt.close()

# --- train per-step align & teacher cos over training
fig, axes = plt.subplots(2, 4, figsize=(22, 9))
for col, r in enumerate(["multi", "masked", "hps", "fullsamp"]):
    t = trn(runs[r])
    for j in range(8):
        if f"train/step_{j}_align_cos" in t: axes[0, col].plot(t.index, t[f"train/step_{j}_align_cos"], label=f"j={j}")
        if f"train/step_{j}_teacher_cos_sim" in t: axes[1, col].plot(t.index, t[f"train/step_{j}_teacher_cos_sim"], label=f"j={j}")
    axes[0, col].set_title(f"{r}: train step_j_align_cos"); axes[1, col].set_title(f"{r}: train step_j_teacher_cos_sim")
axes[0, 0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/perstep_train.png", dpi=110); plt.close()
for r in multi_runs:
    t = trn(runs[r])
    for when in [t.index[:4], t.index[-8:]]:
        s = t.loc[when]
        print(r, "train steps", when[0], "-", when[-1], "align", [round(s[f"train/step_{j}_align_cos"].mean(), 3) if f"train/step_{j}_align_cos" in s else None for j in range(8)],
              "teacher", [round(s[f"train/step_{j}_teacher_cos_sim"].mean(), 3) if f"train/step_{j}_teacher_cos_sim" in s else None for j in range(8)])
    nn_ = {j: t[f"train/step_{j}_align_cos"].notna().mean() for j in range(8) if f"train/step_{j}_align_cos" in t}
    print(r, "frac of log rows having step_j:", {j: round(v, 2) for j, v in nn_.items()})

# --- hps components
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for r in ["hps", "hps_w025", "hps_w010"]:
    t = trn(runs[r])
    sm = lambda s: s.rolling(5, min_periods=1).mean()
    axes[0].plot(t.index, sm(t["train/loss_multi"]), label=r)
    axes[1].plot(t.index, sm(t["train/loss_single"]), label=r)
    axes[2].plot(t.index, sm(t["train/accuracy_single"]), label=r)
    print(r, "loss_multi first/last", t["train/loss_multi"].iloc[:4].mean().round(3), t["train/loss_multi"].iloc[-8:].mean().round(3),
          "loss_single", t["train/loss_single"].iloc[:4].mean().round(3), t["train/loss_single"].iloc[-8:].mean().round(3),
          "acc_single", t["train/accuracy_single"].iloc[:4].mean().round(2), t["train/accuracy_single"].iloc[-8:].mean().round(2),
          "corr(dmulti,dsingle)", np.corrcoef(t["train/loss_multi"].diff().dropna(), t["train/loss_single"].diff().dropna())[0, 1].round(3),
          "corr(multi,single)", np.corrcoef(t["train/loss_multi"], t["train/loss_single"])[0, 1].round(3),
          "corr(multi, sr)", np.corrcoef(t["train/loss_multi"].iloc[4:], t["train/sampling_rate"].iloc[4:])[0, 1].round(3))
for r in ["multi", "fullsamp", "multi_lr3e-5", "sat25", "sat50", "C_multi", "masked", "masked_div05", "masked_div2"]:
    t = trn(runs[r]); axes[0].plot(t.index, t["train/loss"].rolling(5, min_periods=1).mean(), ls=":", label=f"{r} (loss)")
    print(r, "loss first/last", t["train/loss"].iloc[:4].mean().round(3), t["train/loss"].iloc[-8:].mean().round(3), "min", t["train/loss"].min().round(3),
          "acc", t["train/accuracy"].iloc[-8:].mean().round(2) if "train/accuracy" in t else None,
          "acc_strict", t["train/accuracy_strict"].iloc[-8:].mean().round(2) if "train/accuracy_strict" in t else None)
for r in ["single", "single_lr3e-5", "C_single", "A_single"]:
    t = trn(runs[r]); print(r, "loss first/last", t["train/loss"].iloc[:4].mean().round(3), t["train/loss"].iloc[-8:].mean().round(3), "acc last", t["train/accuracy"].iloc[-8:].mean().round(2))
axes[0].set_title("loss_multi (hps, solid) vs total loss of non-hps runs (dotted)"); axes[1].set_title("loss_single"); axes[2].set_title("accuracy_single")
axes[0].legend(fontsize=6); axes[0].set_ylim(0, 2)
for a in axes: a.set_xlabel("step")
plt.tight_layout(); plt.savefig(f"{OUT}/hps_components.png", dpi=110); plt.close()

# --- div penalty
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for r in ["masked", "masked_div05", "masked_div2"]:
    t = trn(runs[r])
    if "train/div_penalty" in t:
        axes[0].plot(t.index, t["train/div_penalty"], label=r)
        dw = 0.5 if r.endswith("05") else 2.0
        print(r, "div_penalty", t["train/div_penalty"].describe().round(4).to_dict(), "frac<1e-3", (t["train/div_penalty"] < 1e-3).mean().round(2),
              "first4", t["train/div_penalty"].iloc[:4].round(4).tolist(), "last4", t["train/div_penalty"].iloc[-4:].round(4).tolist(),
              "weighted share of loss (last)", (dw * t["train/div_penalty"] / t["train/loss"]).iloc[-8:].mean().round(3))
    axes[1].plot(t.index, t["train/query_pair_cos"], label=f"{r} train"); axes[1].plot(t.index, t["train/gold_pair_cos"], ls=":", label=f"{r} gold")
    e = ev(runs[r]); axes[2].plot(e.index, e["eval_query_pair_cos"], marker="o", label=f"{r} eval q-q"); axes[2].plot(e.index, e["eval_gold_pair_cos"], ls=":", label=f"{r} eval g-g")
axes[0].set_title("train/div_penalty"); axes[1].set_title("train query_pair_cos vs gold_pair_cos"); axes[2].set_title("eval query_pair_cos vs gold_pair_cos")
for a in axes: a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/div_penalty.png", dpi=110); plt.close()

# --- geometry train vs eval
geo = ["query_pair_cos", "gold_pair_cos", "align_margin", "gold_neg_cos", "align_cos"]
fig, axes = plt.subplots(1, 5, figsize=(26, 5))
for r in ["multi", "masked", "hps", "fullsamp", "sat25", "C_multi"]:
    t = trn(runs[r]); e = ev(runs[r])
    for a, g in zip(axes, geo):
        l, = a.plot(t.index, t[f"train/{g}"], alpha=.6, label=f"{r} train")
        a.plot(e.index, e[f"eval_{g}"], marker="o", ls="--", color=l.get_color(), label=f"{r} eval")
        a.set_title(g)
axes[0].legend(fontsize=6)
plt.tight_layout(); plt.savefig(f"{OUT}/geometry_train_vs_eval.png", dpi=110); plt.close()
print("\nGEOMETRY final (train mean last 4 logs | eval final | eval step0)")
for r in multi_runs:
    t = trn(runs[r]); e = ev(runs[r])
    print(r, {g: (round(t[f"train/{g}"].iloc[-4:].mean(), 3), round(e[f"eval_{g}"].iloc[-1], 3), round(e[f"eval_{g}"].iloc[0], 3)) for g in geo},
          "eval_pairwise", round(e["eval_pairwise_cos_sim"].iloc[-1], 3), "same_top1", e["eval_same_top1_pct"].iloc[-1], "repeat", round(e["eval_repeat_pct"].iloc[-1], 1),
          "eval_acc", e["eval_acc"].iloc[-1], "step0acc", e["eval_step_0_acc"].iloc[-1])

# query_pair_cos vs sampling rate
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for r in ["multi", "masked", "hps", "hps_w010", "fullsamp", "sat25", "sat50", "multi_lr3e-5", "C_multi"]:
    t = trn(runs[r])
    ax[0].plot(t["train/sampling_rate"], t["train/query_pair_cos"], ".", label=r, alpha=.7)
    e = ev(runs[r]); tt = t.reindex(e.index, method="nearest")
    ax[1].plot(e.index, t["train/query_pair_cos"].reindex(e.index, method="nearest") - e["eval_query_pair_cos"], marker="o", label=r)
    tr_ = t[t.index > 250]
    print(r, "corr(query_pair_cos, sr) after 250:", np.corrcoef(tr_["train/sampling_rate"], tr_["train/query_pair_cos"])[0, 1].round(3) if tr_["train/sampling_rate"].std() > 0 else "const sr",
          "train qq @sr<.2:", np.round(t[t["train/sampling_rate"] < .2]["train/query_pair_cos"].mean(), 3), "@sr>.8:", np.round(t[t["train/sampling_rate"] > .8]["train/query_pair_cos"].mean(), 3))
ax[0].set_xlabel("train/sampling_rate"); ax[0].set_ylabel("train/query_pair_cos"); ax[0].legend(fontsize=7)
ax[1].set_title("train(teacher-forced mix) minus eval(free-running) query_pair_cos"); ax[1].legend(fontsize=7); ax[1].axhline(0, c="k")
plt.tight_layout(); plt.savefig(f"{OUT}/qq_vs_sampling_rate.png", dpi=110); plt.close()

# --- sanity checks
print("\nSANITY")
for r, df in runs.items():
    issues = []
    for col in df.columns:
        s = df[col].dropna()
        if len(s) == 0: issues.append(f"{col}:allNaN"); continue
        if col.startswith("_") : continue
        if s.nunique() == 1 and len(s) > 3: issues.append(f"{col}:const={s.iloc[0]}")
        if np.isinf(s).any(): issues.append(f"{col}:inf")
    print(r, issues[:15])
    t = trn(df)
    if "train/sampling_rate" in t:
        print("   sr first/last", t["train/sampling_rate"].iloc[0].round(4), t["train/sampling_rate"].iloc[-1].round(4))
    e = ev(df)
    print("   eval_acc vs step_0_acc identical?", (e["eval_acc"] - e.get("eval_step_0_acc", e["eval_acc"])).abs().max() if "eval_step_0_acc" in e else "n/a",
          " eval align_cos range", e["eval_align_cos"].min().round(3), e["eval_align_cos"].max().round(3), " pairwise-vs-qq diff", (e["eval_pairwise_cos_sim"] - e["eval_query_pair_cos"]).abs().max().round(4) if "eval_pairwise_cos_sim" in e else "")
    if "train/pairwise_cos_sim" in t:
        print("   train pairwise vs query_pair diff max", (t["train/pairwise_cos_sim"] - t["train/query_pair_cos"]).abs().max().round(4))
    if "train/accuracy" in t: print("   train acc last", t["train/accuracy"].iloc[-4:].round(2).tolist(), " max", t["train/accuracy"].max())
