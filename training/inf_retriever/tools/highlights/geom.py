"""Query-target similarity and rho for the highlight runs (runs.py) in one frozen passage space. GPU if available.

Two passes over the space's passage shards (the full 25.86M chunks_v5 corpus):
  pass 1  collect every gold passage vector of QAMPARI test, 20k random passages, and the exact top-100 neighbours
          of every single run's query vectors (exact inner product on unit vectors = cosine);
  pass 2  the exact top-100 neighbours of each question's gold centroid.

Query-target similarity (as tools/target_coverage.py, session F 2026-11-16), per question, averaged over its targets:
  closest    each target's cosine to its closest query vector (max over the k vectors)
  hungarian  targets matched one-to-one to the k vectors (max total cosine) use their matched vector; unmatched targets
             (more targets than k) use the closest one. For a single run both = the mean cosine over targets.
  A target (gold cluster) counts as its passage closest to the query vector. q_random = mean cosine of the run's query
  vectors to the 20k random passages; lift = value - q_random.

rho (rho_analysis/, 2026-09), per question, with each target represented by its highest-scored gold passage:
  D            largest Euclidean distance between two targets (unit vectors: d = sqrt(2 - 2 cos))
  r_k(x)       distance from point x to its k-th nearest passage in the whole corpus
  rho_oracle   D / r_k(gold centroid)         (centroid = normalised mean of the targets)
  rho_query    D / r_k(the single run's query)
  rho > 2: no single vector can hold all targets in its top k; rho < sqrt(2): one vector can in principle.

    python training/inf_retriever/tools/highlights/geom.py --space inf   -> results/highlights/geom_inf.json
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from geometry_eval import load_shard  # noqa: E402
from perq import lists_for  # noqa: E402
from runs import OUT, SPACES, TEST, runs  # noqa: E402

KS = [5, 10, 20, 50, 100]
K = max(KS)


def load_q(r, n):
    q = np.load(r["dir"] + "/test_qemb.npy" if "dir" in r else r["qemb"]).astype(np.float32)
    if q.ndim == 2:
        q = q.reshape(n, -1, q.shape[-1])
    assert q.shape[0] == n, (r["name"], q.shape)
    if r["mode"] == "single":
        assert q.shape[1] == 1, (r["name"], q.shape)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


class TopK:
    """Running exact top-K cosine over the corpus for a fixed set of query vectors (rows of Q)."""

    def __init__(self, Q, dev):
        self.Q = torch.from_numpy(Q).to(dev)
        self.dev = dev
        self.val = torch.full((K, len(Q)), -2.0, device=dev)
        self.idx = torch.full((K, len(Q)), -1, dtype=torch.long, device=dev)

    def add(self, emb, offset, chunk):
        for s in range(0, len(emb), chunk):
            e = emb[s:s + chunk].to(self.dev, non_blocking=True)
            v, i = (e @ self.Q.T).topk(min(K, len(e)), dim=0)
            v = torch.cat([self.val, v])
            i = torch.cat([self.idx, i + offset + s])
            self.val, j = v.topk(K, dim=0)
            self.idx = torch.gather(i, 0, j)


def main(a):
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(a.threads)
    chunk = 200_000 if dev == "cuda" else 50_000
    data = [json.loads(l) for l in open(TEST)]
    n = len(data)
    # clusters: list of [(id, dataset score)]
    cl = [[[(str(d["id"]), float(d.get("score") or 0)) for d in (c if isinstance(c, list) else [c])]
           for c in (ex.get("ground_truths") or ex.get("positive_ctxs"))] for ex in data]
    need = {g for q in cl for c in q for g, _ in c}
    R = [r for r in runs() if r["space"] == a.space]
    Qs = {r["name"]: load_q(r, n) for r in R}
    singles = [r["name"] for r in R if r["mode"] == "single"]
    log(f"space {a.space} on {dev}: {len(R)} runs ({len(singles)} single), {len(need)} gold ids; "
        f"dims {sorted({q.shape[-1] for q in Qs.values()})}")
    files = sorted(glob.glob(SPACES[a.space]))
    rng = np.random.default_rng(0)

    # pass 1: golds, random passages, single-query kNN
    tk = TopK(np.concatenate([Qs[s][:, 0] for s in singles]), dev) if singles else None
    gv, rand, allids, off = {}, [], [], 0
    for f in files:
        ids, emb = load_shard(f)
        for i, x in enumerate(ids):
            if x in need:
                gv[x] = emb[i].clone()
        rand.append(emb[rng.choice(len(ids), 20000 // len(files) + 1, replace=False)])
        if tk:
            tk.add(emb, off, chunk)
        allids.append(ids)
        off += len(ids)
        log(f"pass 1 {os.path.basename(f)}: {off} passages, {len(gv)}/{len(need)} golds")
        del emb
    rand = torch.cat(rand)
    ntot = off

    # targets: per question, clusters with >= 1 passage in the corpus; representative = highest dataset score found
    found = [[[g for g, _ in c if g in gv] for c in q] for q in cl]
    reps = []
    for qi in range(n):
        rr = []
        for c in cl[qi]:
            c = [(g, s) for g, s in c if g in gv]
            if c:
                rr.append(max(c, key=lambda t: t[1])[0])
        reps.append(rr)
    D, gcos, cents = [], [], []
    for qi in range(n):
        if not reps[qi]:  # no gold passage of this question is in the corpus
            D.append(float("nan")); gcos.append(float("nan")); cents.append(np.zeros(rand.shape[1], np.float32))
            continue
        V = torch.stack([gv[g] for g in reps[qi]]).double()
        C = V @ V.T
        m = len(V)
        D.append(float(torch.sqrt(torch.clamp(2 - 2 * C, min=0)).max()) if m > 1 else 0.0)
        gcos.append(float((C.sum() - m) / (m * (m - 1))) if m > 1 else float("nan"))
        c = V.mean(0)
        cents.append((c / c.norm()).float().numpy())
    log(f"targets: {sum(map(len, reps))} clusters found / {sum(map(len, cl))}; questions with <2 targets: "
        f"{sum(len(r) < 2 for r in reps)}")

    # pass 2: centroid kNN
    tc = TopK(np.stack(cents), dev)
    off = 0
    for f in files:
        ids, emb = load_shard(f)
        tc.add(emb, off, chunk)
        off += len(ids)
        log(f"pass 2 {os.path.basename(f)}")
        del emb
    dist = lambda v: torch.sqrt(torch.clamp(2 - 2 * v.double(), min=0)).cpu().numpy()  # (K, cols)
    rc = dist(tc.val)
    qinfo = dict(n_targets=[len(r) for r in reps], n_clusters=[len(q) for q in cl], diameter=D, gold_pair_cos=gcos,
                 r_centroid={k: rc[k - 1].tolist() for k in KS},
                 rho_oracle={k: [D[i] / max(rc[k - 1][i], 1e-9) for i in range(n)] for k in KS})

    out = dict(space=a.space, n_passages=ntot, ks=KS, questions=qinfo, runs={})
    pkls = {}
    if tk:
        rq = dist(tk.val)
        gidx = tk.idx.cpu().numpy()
        # map global index -> id for the exact top-100 (for the check against the run's saved list)
        cum = np.cumsum([0] + [len(x) for x in allids])
        gid = lambda g: allids[np.searchsorted(cum, g, side="right") - 1][g - cum[np.searchsorted(cum, g, side="right") - 1]]
    for r in R:
        q = Qs[r["name"]]
        qt = torch.from_numpy(q)
        res = dict(k=q.shape[1], mode=r["mode"], group=r["group"], seed=r["seed"], pair=r["pair"])
        res["q_random"] = float((qt.reshape(-1, q.shape[-1]) @ rand.T).mean())
        clo, hun, qpc = [], [], []
        for i in range(n):
            if not reps[i]:
                clo.append(float("nan")); hun.append(float("nan"))
                continue
            cos = np.stack([(torch.stack([gv[g] for g in c]) @ qt[i].T).max(0).values.numpy()
                            for c in found[i] if c], 1)  # (k, m)
            closest = cos.max(0)
            h = closest.copy()
            rows, cols = linear_sum_assignment(cos, maximize=True)
            h[cols] = cos[rows, cols]
            clo.append(float(closest.mean()))
            hun.append(float(h.mean()))
            if q.shape[1] > 1:
                P = q[i] @ q[i].T
                kk = len(P)
                qpc.append(float((P.sum() - kk) / (kk * (kk - 1))))
        res.update(closest=clo, hungarian=hun)
        if qpc:
            res["query_pair_cos"] = qpc
        if r["mode"] == "single":
            j = singles.index(r["name"])
            cols = slice(j * n, (j + 1) * n)
            res["r_query"] = {k: rq[k - 1, cols].tolist() for k in KS}
            res["rho_query"] = {k: [D[i] / max(rq[k - 1, cols][i], 1e-9) for i in range(n)] for k in KS}
            saved = lists_for(r, pkls)
            ov = [len(set(saved[i][0][:K]) & {gid(int(g)) for g in gidx[:, j * n + i]}) / K for i in range(n)]
            res["exact_vs_saved_top100_overlap"] = float(np.mean(ov))
            log(f"{r['name']}: exact top-100 vs saved list overlap {res['exact_vs_saved_top100_overlap']:.4f}")
        out["runs"][r["name"]] = res
        log(f"{r['name']}: k={q.shape[1]} closest {np.mean(clo):.4f} hungarian {np.mean(hun):.4f} "
            f"q_random {res['q_random']:.4f}")
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/geom_{a.space}.json", "w"))
    r100 = np.array(qinfo["rho_oracle"][100])
    log(f"rho_oracle@100 median {np.median(r100):.3f}, frac >= sqrt2 {np.mean(r100 >= np.sqrt(2)):.3f}, "
        f"frac > 2 {np.mean(r100 > 2):.3f}; wrote {OUT}/geom_{a.space}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, choices=list(SPACES))
    ap.add_argument("--threads", type=int, default=16)
    main(ap.parse_args())
