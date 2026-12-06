"""Per-vector and per-question MRecall@100 for the highlight runs (runs.py). CPU only, ~1 min.

For every multi run (k query vectors, each with its own top-500 list):
  vec_j        MRecall@100 / Recall@100 of vector j's own top-100 list
  rrf          the k lists merged by RRF (c = 60) = the headline score (checked against the registry)
  best_vec     a question counts as covered if at least one vector covers all its golds on its own
  union        the union of the k top-100 lists (a 100*k budget; an upper bound for any merge of the k lists)
For every single run: its top-100 list. Per question (0/1) for the rrf / single lists, for the win analysis.
Scoring = fusion_eval.score (gold-id clusters; a question with > 100 clusters needs 100).

    python training/inf_retriever/tools/highlights/perq.py   -> results/highlights/perq.json
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from fusion_eval import clusters, rrf  # noqa: E402
from runs import LOWSIM, OUT, TEST, runs  # noqa: E402

TOPK = 100


def hits(top, golds):
    """top: collection of ids; golds: list of id sets. Returns (mrecall 0/1, recall fraction)."""
    top = set(top)
    h = [bool(c & top) for c in golds]
    need = min(len(h), TOPK)
    return int(sum(h) >= need), sum(h) / len(h)


def lists_for(r, pkls):
    """Returns per question a list of k ranked id lists."""
    if "dir" in r:
        sp = f"{r['dir']}/test_steps.jsonl"
        if r["mode"] == "multi":
            return [[[str(x) for x in l["ids"]] for l in json.loads(line)["lists"]] for line in open(sp)]
        return [[[str(c["id"]) for c in json.loads(line)["ctxs"]]] for line in open(f"{r['dir']}/test/qampari.jsonl")]
    if r["pkl"] not in pkls:
        pkls[r["pkl"]] = pickle.load(open(r["pkl"], "rb"))
    ids, _ = pkls[r["pkl"]][r["key"]]
    n = 531
    k = len(ids) // n
    assert len(ids) == n * k, (r["key"], len(ids))
    return [[[str(x) for x in ids[i * k + j]] for j in range(k)] for i in range(n)]


def main():
    golds = clusters(TEST)
    low = [int(x) for x in open(LOWSIM).read().split()]
    lowset = set(low)
    n = len(golds)
    pkls = {}
    res = {}
    pct = lambda v, idx: round(100 * float(np.mean([v[i] for i in idx])), 2)
    ALL = list(range(n))
    for r in runs():
        L = lists_for(r, pkls)
        assert len(L) == n, (r["name"], len(L))
        k = len(L[0])
        out = dict(k=k, group=r["group"], space=r["space"], mode=r["mode"], seed=r["seed"], pair=r["pair"], sel=r["sel"],
                   reg_all=r["reg_all"], reg_low=r["reg_low"])
        if r["mode"] == "multi":
            fused = [rrf(L[i])[:TOPK] for i in range(n)]
            vec = [[hits(L[i][j][:TOPK], golds[i]) for i in range(n)] for j in range(k)]
            out["vec"] = [dict(mrecall_all=pct([x[0] for x in v], ALL), mrecall_low=pct([x[0] for x in v], low),
                               recall_all=pct([x[1] for x in v], ALL), recall_low=pct([x[1] for x in v], low)) for v in vec]
            best = [max(vec[j][i][0] for j in range(k)) for i in range(n)]
            uni = [hits(set().union(*[L[i][j][:TOPK] for j in range(k)]), golds[i])[0] for i in range(n)]
            out["best_vec_all"], out["best_vec_low"] = pct(best, ALL), pct(best, low)
            out["union_all"], out["union_low"] = pct(uni, ALL), pct(uni, low)
        else:
            fused = [L[i][0][:TOPK] for i in range(n)]
        hq = [hits(fused[i], golds[i]) for i in range(n)]
        out["perq"] = [x[0] for x in hq]
        out["perq_recall"] = [round(x[1], 4) for x in hq]
        out["mrecall_all"], out["mrecall_low"] = pct(out["perq"], ALL), pct(out["perq"], low)
        out["recall_all"] = pct(out["perq_recall"], ALL)
        ok = (not r["reg_all"]) or (abs(out["mrecall_all"] - float(r["reg_all"])) < 0.01 and
                                    abs(out["mrecall_low"] - float(r["reg_low"])) < 0.01)
        out["matches_registry"] = ok
        res[r["name"]] = out
        print(f"{r['name']:62s} k={k} mrecall {out['mrecall_all']:6.2f} / {out['mrecall_low']:6.2f} "
              f"(registry {r['reg_all']} / {r['reg_low']}) {'OK' if ok else 'MISMATCH'}", flush=True)
    for name, o in res.items():
        if o["pair"]:
            s, m = res[o["pair"]]["perq"], o["perq"]
            for part, idx in (("all", ALL), ("low", low)):
                o[f"wtl_{part}"] = dict(win=sum(m[i] > s[i] for i in idx), loss=sum(m[i] < s[i] for i in idx),
                                        both=sum(m[i] and s[i] for i in idx), neither=sum(not m[i] and not s[i] for i in idx))
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(lowsim=low, results=res), open(f"{OUT}/perq.json", "w"))
    print("wrote", f"{OUT}/perq.json", "mismatches:", [k for k, o in res.items() if not o["matches_registry"]])


if __name__ == "__main__":
    main()
