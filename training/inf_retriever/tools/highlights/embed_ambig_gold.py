"""Embed AmbigQA test gold evidence passages with base INF-Retriever, the way the frozen corpus was embedded. GPU.

AmbigQA golds have no corpus ids: each question's `positive_ctxs` is one group of evidence passages per answer (text
only, from a different Wikipedia dump than chunks_v5). For the geometry analyses each group is a target; its passages
are embedded here. Embedding follows gen_embed_new.py's sentence-transformers branch (model.encode on
"<title> <text>", fp16). Before embedding, the procedure is checked against the stored corpus vectors
(shared_frozen_base_512 shard 00, first 256 passages of chunks_v5.tsv): the max_seq_length that reproduces them is used.

    python training/inf_retriever/tools/highlights/embed_ambig_gold.py  -> results/highlights/ambig_gold_emb.pkl
"""
import csv
import json
import pickle
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

GOLD = "data/ambiguous/qampari_embeddings_data/ambignq+nqopen-all_multi_answer_evidence_dev_2_to_5_ctxs.jsonl"
SHARD0 = "wikipedia_embeddings/qampari/shared_frozen_base_512/passages_00"
TSV = "/scratch/hc3337/wikipedia_chunks/chunks_v5.tsv"
OUT = "results/highlights/ambig_gold_emb.pkl"
csv.field_size_limit(sys.maxsize)


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def main():
    model = SentenceTransformer("infly/inf-retriever-v1-1.5b", trust_remote_code=True).cuda().half().eval()
    ids0, emb0 = pickle.load(open(SHARD0, "rb"))
    emb0 = norm(np.asarray(emb0[:256], dtype=np.float32))
    rows = []
    with open(TSV) as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for row in r:
            rows.append(row)
            if len(rows) == 256:
                break
    assert [x[0] for x in rows] == [str(i) for i in ids0[:256]], "shard 00 order differs from the TSV"
    texts = [f"{x[2]} {x[1]}" for x in rows]
    best = None
    for msl in (512, 8192):
        model.max_seq_length = msl
        e = norm(model.encode(texts, batch_size=32).astype(np.float32))
        c = (e * emb0).sum(1)
        print(f"max_seq_length {msl}: cos to stored corpus vectors min {c.min():.5f} mean {c.mean():.5f}", flush=True)
        if best is None or c.mean() > best[1]:
            best = (msl, c.mean())
    assert best[1] > 0.995, f"cannot reproduce corpus embeddings ({best})"
    model.max_seq_length = best[0]
    data = [json.loads(l) for l in open(GOLD)]
    keys, texts = [], []
    for qi, ex in enumerate(data):
        for gi, grp in enumerate(ex["positive_ctxs"]):
            for pi, p in enumerate(grp):
                keys.append((qi, gi, pi))
                texts.append(f"{p.get('title') or ''} {p['text']}".strip())
    emb = norm(model.encode(texts, batch_size=32, show_progress_bar=False).astype(np.float32))
    pickle.dump(dict(keys=keys, emb=emb, max_seq_length=best[0], check_cos=float(best[1]),
                     questions=[ex["question"] for ex in data]), open(OUT, "wb"))
    print(f"embedded {len(keys)} evidence passages of {len(data)} questions with max_seq_length {best[0]} -> {OUT}")


if __name__ == "__main__":
    main()
