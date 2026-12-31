"""Checks mmr_rerank.py against the original baselines/reranking/mmr.py on real Single lists. Run from the paper-repro checkout root.
1. same order as the original Reranker for all 500 passages, every lambda, 24 questions (3 from each LM x dataset);
2. lambda = 1 returns Single's own order.
Scores are passed at full precision, as the paper's gen_ret_and_eval.py wrote them; rounding them to 32-bit text flips ties of ~1e-8.
"""
import argparse, contextlib, importlib.util, io, os, pickle, sys
from multiprocessing import Pool
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mmr_rerank as M

spec = importlib.util.spec_from_file_location('orig_mmr', f'{HERE}/../../baselines/reranking/mmr.py')
orig = importlib.util.module_from_spec(spec); spec.loader.exec_module(orig)


def check(job):
    name, lam, ids, sc, sim = job
    r = orig.Reranker(tokenizer=None, model=None, device='cpu', args=argparse.Namespace(_lambda=lam, num_docs=500))
    r.similarity_matrix = sim[None]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        got = r.rerank([{'ctxs': [{'id': d, 'score': str(float(s))} for d, s in zip(ids, sc)]}])
    s = np.asarray(sc, dtype=np.float64)
    mine, _ = M.mmr_order(s / s.max(), sim, lam, 500)
    return name, lam, [c['id'] for c in got[0]['ctxs']] == [ids[i] for i in mine], [ids[i] for i in mine] != list(ids)


if __name__ == '__main__':
    picks = []
    for lm in M.LMS:
        for ds in ('ambiguous_qe', 'qampari'):
            ids, sc = pickle.load(open(f'{M.D}/eval/{lm}/{ds}/top500_full.pkl', 'rb'))[f'{lm}_single_0']
            picks += [(f'{lm}/{ds}/q{q}', ids[q], sc[q]) for q in (0, 200, 400)]
    row, V = M.load_vectors({d for _, ids, _ in picks for d in ids})
    jobs = []
    for name, ids, sc in picks:
        v = V[[row[d] for d in ids]]; sim = v @ v.T
        assert M.mmr_order(np.asarray(sc, float) / sc.max(), sim, 1.0, 500)[0] == list(range(500)), f'{name}: lambda 1 changed the order'
        jobs += [(name, lam, ids, sc, sim) for lam in M.LAMBDAS]
    with Pool(8) as p:
        res = p.map(check, jobs, chunksize=1)
    bad = [r[:2] for r in res if not r[2]]
    print(f'{len(res)} comparisons, {len(bad)} differ from the original {bad}; order changed vs Single in {sum(r[3] for r in res)}')
    assert not bad
    print('PASS')
