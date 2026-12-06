"""AmbigQA version of geom.py: query-target similarity and rho for runs.ambig_runs(), frozen INF space. GPU if available.

Targets = the answers' evidence groups (positive_ctxs), embedded by embed_ambig_gold.py with base INF-Retriever (they
are not corpus passages). A target's cosine to a query = max over its evidence passages; its representative for D and
the centroid = the group's first passage (grp[0], as the training-data pipeline uses). Corpus = the full chunks_v5 INF
embeddings (shared_frozen_base_512), one pass: 20k random passages + exact top-100 of every single run's query and of
every gold centroid. Definitions as in geom.py.

    python training/inf_retriever/tools/highlights/ambig_geom.py  -> results/highlights/ambig_geom_inf.json
"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from geom import KS, TopK, load_q  # noqa: E402
from geometry_eval import load_shard  # noqa: E402
from runs import OUT, SPACES, ambig_runs  # noqa: E402


def main():
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(16)
    chunk = 200_000 if dev == "cuda" else 50_000
    G = pickle.load(open(f"{OUT}/ambig_gold_emb.pkl", "rb"))
    n = len(G["questions"])
    groups = [dict() for _ in range(n)]  # question -> {group index: [vectors]}
    for (qi, gi, pi), e in zip(G["keys"], G["emb"]):
        groups[qi].setdefault(gi, []).append(torch.from_numpy(e))
    tg = [[torch.stack(groups[i][g]) for g in sorted(groups[i])] for i in range(n)]
    D, gcos, cents = [], [], []
    for i in range(n):
        V = torch.stack([t[0] for t in tg[i]]).double()
        C = V @ V.T
        m = len(V)
        D.append(float(torch.sqrt(torch.clamp(2 - 2 * C, min=0)).max()) if m > 1 else 0.0)
        gcos.append(float((C.sum() - m) / (m * (m - 1))) if m > 1 else float("nan"))
        c = V.mean(0)
        cents.append((c / c.norm()).float().numpy())
    R = ambig_runs()
    Qs = {r["name"]: load_q(r, n) for r in R}
    singles = [r["name"] for r in R if r["mode"] == "single"]
    cols = np.concatenate([Qs[s][:, 0] for s in singles] + [np.stack(cents)])
    tk = TopK(cols, dev)
    log(f"{n} questions, {sum(map(len, tg))} targets; {len(R)} runs; {cols.shape[0]} kNN columns on {dev}")
    files = sorted(glob.glob(SPACES["inf"]))
    rng = np.random.default_rng(0)
    rand, off = [], 0
    for f in files:
        ids, emb = load_shard(f)
        rand.append(emb[rng.choice(len(ids), 20000 // len(files) + 1, replace=False)])
        tk.add(emb, off, chunk)
        off += len(ids)
        log(f"{os.path.basename(f)}: {off} passages")
        del emb
    rand = torch.cat(rand)
    dist = torch.sqrt(torch.clamp(2 - 2 * tk.val.double(), min=0)).cpu().numpy()
    rc = dist[:, len(singles) * n:]
    q = dict(n_targets=[len(t) for t in tg], diameter=D, gold_pair_cos=gcos,
             r_centroid={k: rc[k - 1].tolist() for k in KS},
             rho_oracle={k: [D[i] / max(rc[k - 1][i], 1e-9) for i in range(n)] for k in KS})
    out = dict(space="inf", dataset="ambigqa", n_passages=off, ks=KS, questions=q, runs={},
               gold_embed_check_cos=G["check_cos"])
    for r in R:
        qv = Qs[r["name"]]
        qt = torch.from_numpy(qv)
        res = dict(k=qv.shape[1], mode=r["mode"], group=r["group"], seed=r["seed"], pair=r["pair"],
                   q_random=float((qt.reshape(-1, qv.shape[-1]) @ rand.T).mean()))
        clo, hun, qpc = [], [], []
        for i in range(n):
            cos = np.stack([(t @ qt[i].T).max(0).values.numpy() for t in tg[i]], 1)  # (k, m)
            closest = cos.max(0)
            h = closest.copy()
            rows, cs = linear_sum_assignment(cos, maximize=True)
            h[cs] = cos[rows, cs]
            clo.append(float(closest.mean()))
            hun.append(float(h.mean()))
            if qv.shape[1] > 1:
                P = qv[i] @ qv[i].T
                kk = len(P)
                qpc.append(float((P.sum() - kk) / (kk * (kk - 1))))
        res.update(closest=clo, hungarian=hun)
        if qpc:
            res["query_pair_cos"] = qpc
        if r["mode"] == "single":
            j = singles.index(r["name"])
            rq = dist[:, j * n:(j + 1) * n]
            res["r_query"] = {k: rq[k - 1].tolist() for k in KS}
            res["rho_query"] = {k: [D[i] / max(rq[k - 1][i], 1e-9) for i in range(n)] for k in KS}
        out["runs"][r["name"]] = res
        log(f"{r['name']}: closest {np.mean(clo):.4f} hungarian {np.mean(hun):.4f} q_random {res['q_random']:.4f}")
    json.dump(out, open(f"{OUT}/ambig_geom_inf.json", "w"))
    r100 = np.array(q["rho_oracle"][100])
    log(f"rho_oracle@100 median {np.median(r100):.3f}, frac >= sqrt2 {np.mean(r100 >= np.sqrt(2)):.3f}, "
        f"frac > 2 {np.mean(r100 > 2):.3f}")


if __name__ == "__main__":
    main()
