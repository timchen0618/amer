"""Rescore saved QAMPARI test retrievals on the paper's low-sim subset (all-runs report, 2026-11-22). CPU only.

Low-sim = the paper's low-similarity third of QAMPARI test: 177 questions,
data/qampari_5_to_8/large_distance_indices_inf.txt (indices into data/questions/qampari_dev_question_only_5_to_8_ctxs.jsonl,
the AMER repro's question order). It is mapped by question text onto data/amer_data/eval_data/qampari.jsonl (531 q)
and written to data/qampari/test531_lowsim_indices_paper.txt. F's "large third" (168 q) is also scored, for reference.

For each <run>_s<step> dir under results/phaseC/full/qampari:
  - multi (test_steps.jsonl present, k > 1): RRF (c = 60, = retrieval_inf headline) and round robin over the k lists;
  - single (k = 1, or only test/qampari.jsonl): the one list.
Scoring = fusion_eval.score (gold-id clusters, MRecall@100).

    python training/inf_retriever/tools/all_runs/rescore_lowsim.py --out reports/all_runs/rescore_qampari.csv [--workers 16]
"""
import argparse, csv, glob, json, os, re, sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fusion_eval import clusters, score, rrf, round_robin, TEST  # noqa: E402

ROOT = "results/phaseC/full/qampari"
PAPER_Q = "data/questions/qampari_dev_question_only_5_to_8_ctxs.jsonl"
PAPER_LOW = "data/qampari_5_to_8/large_distance_indices_inf.txt"
LOWSIM_OUT = "data/qampari/test531_lowsim_indices_paper.txt"
LARGE3 = "data/qampari/test531_large_distance_indices_inf.txt"


def norm(t):
    return " ".join(t.strip().split())


def build_lowsim():
    paper_q = [norm(json.loads(l)["question_text"]) for l in open(PAPER_Q)]
    test_q = [norm(json.loads(l)["question_text"]) for l in open(TEST)]
    pos = {}
    for i, q in enumerate(test_q):
        pos.setdefault(q, []).append(i)
    low = [int(x) for x in open(PAPER_LOW).read().split()]
    idx = []
    for j in low:
        cands = pos.get(paper_q[j], [])
        assert len(cands) >= 1, f"low-sim question {j} not in test: {paper_q[j]}"
        # duplicates in test: take the occurrence with the same position if possible
        idx.append(j if j in cands else cands[0])
    same_order = paper_q == test_q
    idx = sorted(set(idx))
    with open(LOWSIM_OUT, "w") as f:
        f.write("\n".join(map(str, idx)) + "\n")
    print(f"low-sim: {len(low)} paper indices -> {len(idx)} test indices; same question order: {same_order}", flush=True)
    return idx


GOLDS = None
SUB = None


def init(golds, sub):
    global GOLDS, SUB
    GOLDS, SUB = golds, sub


def one(d):
    name = os.path.basename(d.rstrip("/"))
    m = re.match(r"(.+)_s(\d+)$", name)
    run, step = (m.group(1), int(m.group(2))) if m else (name, -1)
    rows_out = []
    fused = {}
    sp = f"{d}/test_steps.jsonl"
    if os.path.exists(sp):
        rows = [json.loads(l) for l in open(sp)]
        k = len(rows[0]["lists"])
        if k == 1:
            fused["single"] = [r["lists"][0]["ids"] for r in rows]
        else:
            fused["rrf"] = [rrf([l["ids"] for l in r["lists"]]) for r in rows]
            fused["rr"] = [round_robin([l["ids"] for l in r["lists"]]) for r in rows]
    elif os.path.exists(f"{d}/test/qampari.jsonl"):
        k = 1
        fused["single_or_fused"] = [[str(c["id"]) for c in json.loads(l)["ctxs"]] for l in open(f"{d}/test/qampari.jsonl")]
    else:
        return []
    for agg, ids in fused.items():
        if len(ids) != len(GOLDS):
            return [dict(dir=name, run=run, step=step, k=k, agg=agg, note=f"n={len(ids)} != {len(GOLDS)}")]
        rows_out.append(dict(dir=name, run=run, step=step, k=k, agg=agg,
                             test_all=score(ids, GOLDS)[0],
                             test_lowsim=score(ids, GOLDS, SUB["lowsim"])[0],
                             test_large3=score(ids, GOLDS, SUB["large3"])[0], note=""))
    return rows_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dirs", nargs="*", help="default: every dir under " + ROOT)
    a = ap.parse_args()
    golds = clusters(TEST)
    sub = {"lowsim": build_lowsim(), "large3": [int(x) for x in open(LARGE3).read().split()]}
    dirs = a.dirs or sorted(glob.glob(f"{ROOT}/*_s*/"))
    out = []
    with Pool(a.workers, initializer=init, initargs=(golds, sub)) as p:
        for i, r in enumerate(p.imap_unordered(one, dirs, chunksize=2)):
            out += r
            if i % 50 == 0:
                print(f"{i}/{len(dirs)}", flush=True)
    out.sort(key=lambda r: (r["run"], r["step"], r["agg"]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dir", "run", "step", "k", "agg", "test_all", "test_lowsim", "test_large3", "note"])
        w.writeheader()
        w.writerows(out)
    print(f"wrote {len(out)} rows to {a.out}")


if __name__ == "__main__":
    main()
