"""AmbigQA version of perq.py: per-vector and per-question MRecall@100 for runs.ambig_runs(). CPU, ~15 min (one scan of
chunks_v5.tsv for passage text).

AmbigQA has no gold passage ids; a question is covered when every answer (alias list) appears in some top-100 passage,
by the paper's has_answer (fe0bd78 src/eval_utils, imported from the paper-repro worktree). k = 2 vectors.
Columns as in perq.py: vec_j, rrf (headline, checked against the registry), best_vec, union (200-passage budget).

    python training/inf_retriever/tools/highlights/ambig_perq.py   -> results/highlights/ambig_perq.json
"""
import csv
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
PAPER = "/scratch/hc3337/projects/autoregressive/.claude/worktrees/paper-repro"
sys.path.insert(0, PAPER)
from fusion_eval import rrf  # noqa: E402
from runs import AMBIG_GOLD, AMBIG_LOWSIM, OUT, ambig_runs  # noqa: E402
from src.eval_utils import SimpleTokenizer, has_answer  # noqa: E402

TSV = "/scratch/hc3337/wikipedia_chunks/chunks_v5.tsv"
TOPK = 100
csv.field_size_limit(sys.maxsize)


def main():
    gold = [json.loads(l) for l in open(AMBIG_GOLD)]
    answers = [g["answers"] for g in gold]
    n = len(gold)
    low = [int(x) for x in open(AMBIG_LOWSIM).read().split()]
    R = ambig_runs()
    pk = {}
    L = {}
    for r in R:
        if r["pkl"] not in pk:
            pk[r["pkl"]] = pickle.load(open(r["pkl"], "rb"))
        ids, _ = pk[r["pkl"]][r["key"]]
        k = len(ids) // n
        assert k * n == len(ids), (r["key"], len(ids))
        L[r["name"]] = [[[str(x) for x in ids[i * k + j]] for j in range(k)] for i in range(n)]
    pk.clear()
    fused = {nm: [rrf(l)[:TOPK] if len(l) > 1 else l[0][:TOPK] for l in v] for nm, v in L.items()}
    need = [set() for _ in range(n)]
    for nm, v in L.items():
        for i in range(n):
            for l in v[i]:
                need[i].update(l[:TOPK])
            need[i].update(fused[nm][i])
    allneed = set().union(*need)
    print(f"{len(allneed)} distinct passages to look up", flush=True)
    text = {}
    with open(TSV) as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for row in rd:
            if row[0] in allneed:
                text[row[0]] = row[1]
    assert len(text) == len(allneed), f"{len(allneed) - len(text)} passages missing"
    tok = SimpleTokenizer()
    hit = [{} for _ in range(n)]  # passage id -> tuple of answer hits
    for i in range(n):
        for d in need[i]:
            hit[i][d] = tuple(bool(has_answer(a, text[d], tok)) for a in answers[i])
    print("answer matching done", flush=True)

    def cover(i, docs):
        h = np.zeros(len(answers[i]), bool)
        for d in docs:
            h |= hit[i][d]
        return int(h.all()), float(h.mean())

    pct = lambda v, idx: round(100 * float(np.mean([v[i] for i in idx])), 2)
    ALL = list(range(n))
    res = {}
    for r in R:
        v = L[r["name"]]
        k = len(v[0])
        o = dict(k=k, group=r["group"], space=r["space"], mode=r["mode"], seed=r["seed"], pair=r["pair"], sel=r["sel"],
                 reg_all=r["reg_all"], reg_low=r["reg_low"])
        if r["mode"] == "multi":
            vec = [[cover(i, v[i][j][:TOPK]) for i in ALL] for j in range(k)]
            o["vec"] = [dict(mrecall_all=pct([x[0] for x in vv], ALL), mrecall_low=pct([x[0] for x in vv], low),
                             recall_all=pct([x[1] for x in vv], ALL), recall_low=pct([x[1] for x in vv], low)) for vv in vec]
            best = [max(vec[j][i][0] for j in range(k)) for i in ALL]
            uni = [cover(i, set().union(*[v[i][j][:TOPK] for j in range(k)]))[0] for i in ALL]
            o["best_vec_all"], o["best_vec_low"] = pct(best, ALL), pct(best, low)
            o["union_all"], o["union_low"] = pct(uni, ALL), pct(uni, low)
        hq = [cover(i, fused[r["name"]][i]) for i in ALL]
        o["perq"] = [x[0] for x in hq]
        o["perq_recall"] = [round(x[1], 4) for x in hq]
        o["mrecall_all"], o["mrecall_low"] = pct(o["perq"], ALL), pct(o["perq"], low)
        o["matches_registry"] = abs(o["mrecall_all"] - float(r["reg_all"])) < 0.01 and \
            abs(o["mrecall_low"] - float(r["reg_low"])) < 0.01
        res[r["name"]] = o
        print(f"{r['name']:40s} k={k} {o['mrecall_all']:6.2f} / {o['mrecall_low']:6.2f} (registry {r['reg_all']} / "
              f"{r['reg_low']}) {'OK' if o['matches_registry'] else 'MISMATCH'}", flush=True)
    for nm, o in res.items():
        if o["pair"]:
            s, m = res[o["pair"]]["perq"], o["perq"]
            for part, idx in (("all", ALL), ("low", low)):
                o[f"wtl_{part}"] = dict(win=sum(m[i] > s[i] for i in idx), loss=sum(m[i] < s[i] for i in idx),
                                        both=sum(m[i] and s[i] for i in idx), neither=sum(not m[i] and not s[i] for i in idx))
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(lowsim=low, results=res), open(f"{OUT}/ambig_perq.json", "w"))
    print("wrote", f"{OUT}/ambig_perq.json", "mismatches:", [k for k, o in res.items() if not o["matches_registry"]])


if __name__ == "__main__":
    main()
