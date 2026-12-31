"""MMR re-ranking baseline (paper Appendix A.7) on the Single runs' top-500 lists.

Same selection rule as baselines/reranking/mmr.py (Reranker.add_one_document): start from the top-ranked passage, then keep
adding the passage with the highest  lambda * relevance - (1 - lambda) * max similarity to the passages already picked.
The only difference is speed: the max similarity is kept as a running maximum. test_mmr_rerank.py checks both give the same order.
Relevance:
  code   retrieval score / the question's top score. What the paper's code does; the main result.
  cos    cosine between query vector and passage. The paper's formula; reported as an extra row.
Passage similarity: cosine of the stored full-index vectors (the original re-encoded the passages with the same retriever).

usage: python mmr_rerank.py <test|dev> <ds>     (all four LMs, three seeds)
  test reads eval/<lm>/<ds>/top500_full.pkl; dev (questions for picking lambda) reads eval/<lm>/<ds>/baselines/top500_dev.pkl
  output: eval/<lm>/<ds>/baselines/mmr_<split>.pkl = {<run>__mmr-<rel>-l<lambda>: (top-100 ids, scores)}, input format of score.py
"""
import glob, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np

D = '/scratch/hc3337/projects/autoregressive/paper_repro_data'
INDEX = '/scratch/hc3337/projects/autoregressive/wikipedia_embeddings/qampari/shared_frozen_base_512/*'
LMS, SEEDS = ('llama-1b', 'llama-3b', 'qwen3-4b', 'llama-8b'), (0, 1, 2)
LAMBDAS, RELS = (0.5, 0.75, 0.9), ('code', 'cos')
COMBOS = [(r, l) for r in RELS for l in LAMBDAS] + [('code', 1.0)]  # lambda 1 = no re-ranking, control only
DEPTH, KEEP = 500, 100


def mmr_order(rel, sim, lam, k):
    """Indices of the k passages MMR picks, in order, and their MMR scores (first one: its relevance, as in the original)."""
    lam_rel = lam * np.asarray(rel, dtype=np.float64)
    order, scores = [0], [float(rel[0])]
    closest = sim[0].astype(np.float64)
    free = np.ones(len(lam_rel), dtype=bool)
    free[0] = False
    for _ in range(k - 1):
        s = np.where(free, lam_rel - (1 - lam) * closest, -np.inf)
        i = int(np.argmax(s))
        order.append(i); scores.append(float(s[i]))
        free[i] = False
        np.maximum(closest, sim[i], out=closest)
    return order, scores


def _read_shard(path):
    ids, emb = pickle.load(open(path, 'rb'))
    at = [(ROW[d], j) for j, d in enumerate(ids) if d in ROW]
    if not at:
        return np.zeros(0, int), np.zeros((0, 1536), 'float32')
    rows, js = map(np.array, zip(*at))
    v = np.asarray(emb)[js].astype('float32')
    return rows, v / np.linalg.norm(v, axis=1, keepdims=True)


def load_vectors(need, procs=8):
    """Unit-length index vectors of the passages in `need`; returns ({id: row}, matrix)."""
    global ROW
    ROW = {d: i for i, d in enumerate(sorted(need))}
    V, seen = np.zeros((len(ROW), 1536), 'float32'), np.zeros(len(ROW), bool)
    with Pool(procs) as p:
        for rows, v in p.imap_unordered(_read_shard, sorted(glob.glob(INDEX))):
            V[rows] = v; seen[rows] = True
    assert seen.all(), f'{(~seen).sum()} passages missing from the index'
    return ROW, V


def _rerank_run(job):
    lm, ds, split, run = job
    ids, sc, qnorm = LISTS[job]
    out = {c: ([], []) for c in COMBOS}
    for q, (d, s) in enumerate(zip(ids, sc)):
        d, s = d[:DEPTH], np.asarray(s[:DEPTH], dtype=np.float64)
        v = V[[ROW[x] for x in d]]
        sim = v @ v.T
        rel = {'code': s / s.max(), 'cos': s / qnorm[q]}
        for (r, l), (oi, os_) in out.items():
            o, sco = mmr_order(rel[r], sim, l, KEEP)
            oi.append([d[i] for i in o]); os_.append(sco)
    return job, {f'{run}__mmr-{r}-l{l}': (oi, np.array(os_, 'float32')) for (r, l), (oi, os_) in out.items()}


def main(split, ds):
    global LISTS, V
    LISTS = {}
    for lm in LMS:
        E = f'{D}/eval/{lm}/{ds}'
        d = pickle.load(open(f'{E}/top500_full.pkl' if split == 'test' else f'{E}/baselines/top500_dev.pkl', 'rb'))
        for s in SEEDS:
            run = f'{lm}_single_{s}' + ('' if split == 'test' else '__dev')
            q = np.load(f'{E}/qemb/{run}.npy' if split == 'test' else f'{E}/baselines/qemb/{run}.npy').astype('float32')
            ids, sc = d[run]
            assert len(ids) == len(q) and all(len(x) == DEPTH for x in ids), run
            LISTS[(lm, ds, split, run)] = (ids, sc, np.linalg.norm(q, axis=1))
    t = time.time()
    _, V = load_vectors({x for ids, _, _ in LISTS.values() for l in ids for x in l})
    print(f'{ds} {split}: {len(V)} passage vectors loaded in {time.time() - t:.0f}s', flush=True)
    res = {lm: {} for lm in LMS}
    with Pool(8) as p:
        for job, r in p.imap_unordered(_rerank_run, list(LISTS)):
            res[job[0]].update(r); print('re-ranked', job[3], f'{time.time() - t:.0f}s', flush=True)
    for lm in LMS:
        B = f'{D}/eval/{lm}/{ds}/baselines'
        os.makedirs(B, exist_ok=True)
        pickle.dump(res[lm], open(f'{B}/mmr_{split}.pkl', 'wb'))
        print('saved', f'{B}/mmr_{split}.pkl', len(res[lm]), 'lists')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
