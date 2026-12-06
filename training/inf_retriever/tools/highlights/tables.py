"""Markdown tables for the highlight analyses, from results/highlights/{perq.json, geom_<space>.json}.
Family rows = mean ± sample sd over the seeds of a family (n = 3 for F and the repro, 1 for Nemotron / Qwen3).

    python training/inf_retriever/tools/highlights/tables.py  -> results/highlights/tables.md (+ summary.json)
"""
import json
import os
import sys
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "rho_analysis"))
from runs import OUT  # noqa: E402

SQ2 = np.sqrt(2)


def ms(v, nd=1, sign=False):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return ""
    f = f"{{:{'+' if sign else ''}.{nd}f}}"
    s = f.format(np.mean(v))
    return s + (f" ± {np.std(v, ddof=1):.{nd}f}" if len(v) > 1 else "")


def fam_key(group):
    return group.replace(" single", "").replace(" multi (AMER)", "")


def auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, int)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    p, n = y.sum(), (1 - y).sum()
    if p == 0 or n == 0:
        return float("nan")
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    xs = x[order]
    i = 0
    while i < len(xs):  # average ties
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    return float((ranks[y == 1].sum() - p * (p + 1) / 2) / (p * n))


def main(ds="qampari"):
    if ds == "qampari":
        P = json.load(open(f"{OUT}/perq.json"))
        geoms = {sp: f"{OUT}/geom_{sp}.json" for sp in ("inf", "nemotron", "qwen3")}
    else:
        P = json.load(open(f"{OUT}/ambig_perq.json"))
        geoms = {"inf": f"{OUT}/ambig_geom_inf.json"}
    low = P["lowsim"]
    R = P["results"]
    NQ = len(next(iter(R.values()))["perq"])
    KV = max(o["k"] for o in R.values())
    G = {sp: json.load(open(f)) for sp, f in geoms.items() if os.path.exists(f)}
    md = []
    summ = {}
    multis = OrderedDict()
    for name, o in R.items():
        if o["mode"] == "multi":
            multis.setdefault(o["group"], []).append(name)

    # ---- 1. per-vector MRecall
    for part, sfx, lab in (("all", "_all", f"full test ({NQ} q)"), ("low", "_low", f"low-sim ({len(low)} q)")):
        md += [f"### Per-vector MRecall@100, {lab}", "",
               "| Multi run | n | Single | " + " | ".join(f"Vec {j + 1}" for j in range(KV)) + " | Merged (RRF) | "
               "First-vector effect (vec 1 − single) | Merge effect (RRF − vec 1) | Gap (RRF − single) | Best vector | "
               f"Union of {KV} top-100s | Wins / losses vs single |",
               "|---|---|---|" + "---|" * KV + "---|---|---|---|---|---|---|"]
        for grp, names in multis.items():
            os_ = [R[n] for n in names]
            ss = [R[o["pair"]] for o in os_]
            vec = lambda j: [o["vec"][j][f"mrecall{sfx}"] for o in os_]
            single = [s[f"mrecall{sfx}"] for s in ss]
            rrf = [o[f"mrecall{sfx}"] for o in os_]
            v1 = vec(0)
            wl = [o[f"wtl_{part}"] for o in os_]
            md.append(f"| {grp} | {len(names)} | {ms(single)} | {ms(v1)} | " + " | ".join(ms(vec(j)) for j in range(1, KV)) +
                      f" | {ms(rrf)} | {ms(np.subtract(v1, single), sign=True)} | {ms(np.subtract(rrf, v1), sign=True)} | "
                      f"{ms(np.subtract(rrf, single), sign=True)} | {ms([o[f'best_vec{sfx}'] for o in os_])} | "
                      f"{ms([o[f'union{sfx}'] for o in os_])} | "
                      f"{ms([w['win'] for w in wl], 0)} / {ms([w['loss'] for w in wl], 0)} |")
            summ.setdefault(grp, {})[f"perq_{part}"] = dict(
                single=np.mean(single), vec=[np.mean(vec(j)) for j in range(KV)], rrf=np.mean(rrf),
                first=np.mean(np.subtract(v1, single)), merge=np.mean(np.subtract(rrf, v1)))
        md.append("")

    # ---- 2. query-target similarity
    if G:
        for part, lab in (("all", "full test"), ("low", "low-sim")):
            md += [f"### Query–target similarity, {lab}", "",
                   "| Run | Space | n | q-random | Closest | Hungarian | Lift closest | Lift Hungarian "
                   "| Multi − single, closest lift | Multi − single, Hungarian lift | Query pair cos |",
                   "|---|---|---|---|---|---|---|---|---|---|---|"]
            groups = OrderedDict()
            for name, o in R.items():
                groups.setdefault(o["group"], []).append(name)
            for grp, names in groups.items():
                sp = R[names[0]]["space"]
                if sp not in G:
                    continue
                g = G[sp]["runs"]
                idx = low if part == "low" else list(range(NQ))
                mean = lambda arr: float(np.nanmean([arr[i] for i in idx]))
                qr = [g[n]["q_random"] for n in names]
                clo = [mean(g[n]["closest"]) for n in names]
                hun = [mean(g[n]["hungarian"]) for n in names]
                lc = np.subtract(clo, qr)
                lh = np.subtract(hun, qr)
                dc = dh = qp = ""
                if R[names[0]]["mode"] == "multi":
                    pr = [R[n]["pair"] for n in names]
                    sl = [mean(g[p]["closest"]) - g[p]["q_random"] for p in pr]
                    dc = ms(np.subtract(lc, sl), 3, True)
                    dh = ms(np.subtract(lh, sl), 3, True)
                    qp = ms([mean(g[n]["query_pair_cos"]) for n in names], 3)
                md.append(f"| {grp} | {sp} | {len(names)} | {ms(qr, 3)} | {ms(clo, 3)} | {ms(hun, 3)} | {ms(lc, 3)} | "
                          f"{ms(lh, 3)} | {dc} | {dh} | {qp} |")
            md.append("")

    # ---- 3. rho
    if G:
        md += ["### rho_oracle by passage space (gold-centroid point; no model involved)", "",
               "| Space | k | median rho | frac rho ≥ √2 | frac rho > 2 | low-sim: frac ≥ √2 | rest: frac ≥ √2 "
               "| median gold pair cos |", "|---|---|---|---|---|---|---|---|"]
        lowset = set(low)
        rest = [i for i in range(NQ) if i not in lowset]
        for sp, g in G.items():
            q = g["questions"]
            for k in ("5", "20", "100"):
                r = np.array(q["rho_oracle"][k], float)
                fin = np.isfinite(r)
                md.append(f"| {sp} | {k} | {np.nanmedian(r):.2f} | {np.mean(r[fin] >= SQ2):.1%} | {np.mean(r[fin] > 2):.1%} | "
                          f"{np.nanmean(r[low] >= SQ2):.1%} | {np.nanmean(r[rest] >= SQ2):.1%} | "
                          f"{np.nanmedian(q['gold_pair_cos']):.3f} |")
        md.append("")
        md += ["### rho_query (each single run's own query point), k = 100", "",
               "| Single run | Space | n | median rho_query | frac ≥ √2 | frac > 2 | median r_100 (query) "
               "| median r_100 (centroid) |", "|---|---|---|---|---|---|---|---|"]
        sgroups = OrderedDict()
        for name, o in R.items():
            if o["mode"] == "single" and o["space"] in G:
                sgroups.setdefault(o["group"], []).append(name)
        for grp, names in sgroups.items():
            g = G[R[names[0]]["space"]]
            rq = [np.array(g["runs"][n]["rho_query"]["100"], float) for n in names]
            rr = [np.array(g["runs"][n]["r_query"]["100"], float) for n in names]
            md.append(f"| {grp} | {R[names[0]]['space']} | {len(names)} | {ms([np.nanmedian(x) for x in rq], 2)} | "
                      f"{ms([100 * np.nanmean(x >= SQ2) for x in rq], 1)}% | {ms([100 * np.nanmean(x > 2) for x in rq], 1)}% | "
                      f"{ms([np.nanmedian(x) for x in rr], 3)} | "
                      f"{np.nanmedian(g['questions']['r_centroid']['100']):.3f} |")
        md.append("")
        # win prediction
        md += ["### Does rho predict where multi beats single? (per question, k = 100)", "",
               "AUC = probability that a random question multi wins on (multi covers all golds, single does not) has a higher "
               "score than a random question it loses on. 0.5 = no signal.", "",
               "| Multi run | n | Wins / losses | AUC rho_oracle | AUC rho_query | AUC diameter | AUC low-sim flag "
               "| Gap, rho_oracle < √2 | Gap, rho_oracle ≥ √2 | n (≥ √2) |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        lowflag = np.zeros(NQ)
        lowflag[low] = 1
        for grp, names in multis.items():
            sp = R[names[0]]["space"]
            if sp not in G:
                continue
            g = G[sp]
            q = g["questions"]
            ro = np.array(q["rho_oracle"]["100"], float)
            dia = np.array(q["diameter"], float)
            a = dict(o=[], q=[], d=[], l=[], g_lo=[], g_hi=[], w=[], L=[])
            for n in names:
                m = np.array(R[n]["perq"])
                s = np.array(R[R[n]["pair"]]["perq"])
                rq = np.array(g["runs"][R[n]["pair"]]["rho_query"]["100"], float)
                dis = m != s
                win = (m > s)[dis].astype(int)
                a["o"].append(auc(ro[dis], win))
                a["q"].append(auc(rq[dis], win))
                a["d"].append(auc(dia[dis], win))
                a["l"].append(auc(lowflag[dis], win))
                hi = ro >= SQ2
                a["g_hi"].append(100 * (m[hi].mean() - s[hi].mean()))
                a["g_lo"].append(100 * (m[~hi].mean() - s[~hi].mean()))
                a["w"].append(int((m > s).sum()))
                a["L"].append(int((m < s).sum()))
            md.append(f"| {grp} | {len(names)} | {ms(a['w'], 0)} / {ms(a['L'], 0)} | {ms(a['o'], 2)} | {ms(a['q'], 2)} | "
                      f"{ms(a['d'], 2)} | {ms(a['l'], 2)} | {ms(a['g_lo'], 1, True)} | {ms(a['g_hi'], 1, True)} | "
                      f"{int(np.sum(ro >= SQ2))} |")
        md.append("")
    tag = "" if ds == "qampari" else "ambig_"
    open(f"{OUT}/{tag}tables.md", "w").write("\n".join(md) + "\n")
    json.dump(summ, open(f"{OUT}/{tag}summary.json", "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "qampari")
