"""Gold passage vectors for the Multi3IR ARE port, looked up in the frozen INF index. CPU only.

Multi3IR's ARE trains on precomputed gold document embeddings, the same vectors its retrieval index holds. Here the
index is base INF-Retriever on chunks_v5 (wikipedia_embeddings/qampari/shared_frozen_base_512, fp16, the index every
QAMPARI eval in this repo searches), so every gold id in the training file is looked up there.

Writes <out_dir>/<name>_items.jsonl  {"question": str, "gold_ids": [str, ...]}  (file order of ground_truths)
       <out_dir>/<name>_gold_emb.npz  ids (str), emb (float16, as stored in the index)
and prints question / gold counts, missing ids (must be 0) and vector norms.

    python extract_gold_emb.py --data data/training/clean_v3_hn_s0/qampari/train_data.jsonl --name qampari_s0_train \
        --index_glob 'wikipedia_embeddings/qampari/shared_frozen_base_512/passages_*' --out_dir data/m3ir_port
"""
import argparse
import collections
import glob
import json
import os
import pickle
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--index_glob", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    items, need = [], set()
    with open(args.data) as f:
        for line in f:
            d = json.loads(line)
            gids = [str(g["id"]) for g in d["ground_truths"]]
            assert len(gids) == len(set(gids)), ("duplicate gold id", d.get("qid"))
            items.append({"question": d["question_text"], "gold_ids": gids})
            need.update(gids)
    hist = collections.Counter(len(it["gold_ids"]) for it in items)
    print(f"{len(items)} questions, {len(need)} unique gold ids; golds per question: {dict(sorted(hist.items()))}", flush=True)

    files = sorted(glob.glob(args.index_glob))
    assert files, args.index_glob
    found_ids, found_emb, t0 = [], [], time.time()
    for p in files:
        with open(p, "rb") as f:
            ids, emb = pickle.load(f)
        hit = [i for i, x in enumerate(ids) if str(x) in need]
        if hit:
            found_ids += [str(ids[i]) for i in hit]
            found_emb.append(np.asarray(emb[hit]))
        print(f"{os.path.basename(p)}: {len(ids)} passages, {len(hit)} golds ({time.time() - t0:.0f}s)", flush=True)
        del ids, emb
    emb = np.concatenate(found_emb)
    assert len(found_ids) == len(set(found_ids)), "an id occurs in more than one shard"
    missing = need - set(found_ids)
    print(f"found {len(found_ids)} / {len(need)}; missing {len(missing)}: {sorted(missing)[:10]}", flush=True)
    assert not missing, "gold ids missing from the index"
    n = np.linalg.norm(emb.astype(np.float32), axis=1)
    print(f"emb {emb.shape} {emb.dtype}; norm min {n.min():.4f} mean {n.mean():.4f} max {n.max():.4f}", flush=True)

    with open(f"{args.out_dir}/{args.name}_items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    np.savez(f"{args.out_dir}/{args.name}_gold_emb.npz", ids=np.array(found_ids), emb=emb)
    print(f"wrote {args.out_dir}/{args.name}_items.jsonl and {args.name}_gold_emb.npz", flush=True)


if __name__ == "__main__":
    main()
