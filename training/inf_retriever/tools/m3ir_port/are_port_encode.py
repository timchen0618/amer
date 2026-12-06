"""Query vectors for the ARE port (are_port.py), in the layout the ladder eval reads: (n_questions * K, 1536) float32,
question-major, one .npy per checkpoint, for paper-repro search.py + ladder lscore.py (qemb_eval.sbatch's steps 2-3).

Inference as Multi3IR are/encode.py: bf16 weights, no autocast, batches of 8, max length 256, K-step autoregressive
decode (forward_infer). --ckpt none = untrained (LoRA B = 0, so K = 1 is the base retriever).
--bidirectional = INF's native attention: with --ckpt none --K 1 this must reproduce the untrained-INF query vectors
(results/ladder/base_inf_qampari/test/qv/base_inf.npy, SentenceTransformer fp16) up to rounding; --check compares.

    python are_port_encode.py --ckpt checkpoints/qampari/<run>/step-5000/adapter.pt --K 5 \
        --data data/amer_data/eval_data/qampari.jsonl --out results/m3ir_port/<run>/test/qv/<run>__step-5000.npy
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from are_port import AREPort, format_queries, load_tokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="adapter.pt or 'none'")
    ap.add_argument("--data", required=True, help=".jsonl with question or question_text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16",
                    help="fp16 only for the untrained gate (the untrained-INF reference was embedded in fp16)")
    ap.add_argument("--check", default=None, help=".npy of reference single vectors (n_questions, dim) to compare with")
    args = ap.parse_args()

    if args.ckpt != "none":  # the checkpoint's own training options win (causality, LoRA rank)
        targs = torch.load(args.ckpt, map_location="cpu", weights_only=False)["args"]
        assert targs["lora_r"] == args.lora_r and bool(targs["bidirectional"]) == args.bidirectional, \
            f"checkpoint trained with lora_r={targs['lora_r']} bidirectional={targs['bidirectional']}"
    rows = [json.loads(l) for l in open(args.data)]
    queries = [ex.get("question") or ex.get("question_text") or "" for ex in rows]
    assert all(queries), "empty question"
    torch.manual_seed(0)  # in_proj init when --ckpt none (only used for K > 1)
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    model = AREPort(lora_r=args.lora_r, lora_alpha=float(args.lora_r), dtype=dtype, causal=not args.bidirectional).cuda().eval()
    if args.ckpt != "none":
        model.load_trainable(args.ckpt)
    tok = load_tokenizer()
    out = []
    with torch.no_grad():
        for i in range(0, len(queries), args.batch_size):
            t = tok(format_queries(queries[i:i + args.batch_size]), padding=True, truncation=True,
                    max_length=args.max_length, return_tensors="pt")
            out.append(model.forward_infer(t["input_ids"].cuda(), t["attention_mask"].cuda(), args.K).float().cpu().numpy())
    emb = np.concatenate(out)  # (n, K, dim)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, emb.reshape(-1, emb.shape[-1]).astype(np.float32))
    print(f"[encode] {len(queries)} questions x K={args.K} -> {args.out} {emb.reshape(-1, emb.shape[-1]).shape}", flush=True)
    if args.check:
        ref = np.load(args.check).astype(np.float32)
        ref /= np.linalg.norm(ref, axis=1, keepdims=True)
        cos = (emb[:, 0] * ref).sum(1)
        print(f"[check] first vector vs {args.check}: cos min {cos.min():.5f} mean {cos.mean():.5f}", flush=True)


if __name__ == "__main__":
    main()
