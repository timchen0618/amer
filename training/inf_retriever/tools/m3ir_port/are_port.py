"""Multi3IR's ARE training recipe, ported to INF-Retriever-v1-1.5B on QAMPARI (2026-12-06).

Multi3IR (Song et al., EMNLP 2026; github.com/seokwon99/Multi3IR) reports ARE (our method) beating its single-vector
baseline on its own benchmark. This script runs THEIR recipe on OUR data with INF-Retriever, to test whether the recipe,
rather than the benchmark, explains the sign difference with F / rung d. Code copied from Multi3IR is marked; see
NOTICE.md (MIT). What is theirs, unchanged:
  - the retriever itself is the query LM; base frozen, LoRA r 16, alpha 16 (scale 1) on q/k/v/o of every layer,
    LoRA A kaiming-uniform, B zero (so step 0 = the base retriever), A/B fp32, base bf16;
  - input projection Linear(H, H, bias=False), Xavier-uniform, kept in bf16; NO output projection: the K outputs are the
    last-layer (post-norm) hidden states of the last K positions, L2-normalised, in the frozen document space;
  - teacher forcing on the first K-1 gold vectors of a random subset of <= K golds (golds in file order, truncated to
    max(K, 8)), scheduled sampling = per-slot Bernoulli swap with the model's own first-pass outputs (p 0 until step
    500, then linear to 0.8 over 2000 steps), Hungarian-matched InfoNCE over the micro-batch's golds (a question's other
    golds masked), unmatched slots get no loss;
  - AdamW (wd 0.01), lr x (1 - 0.9 min(1, step/total)) per optimizer step, no warmup, no clipping; micro-batch 8,
    4-step accumulation, 5000 optimizer steps; bf16 autocast over forward + loss (= Lightning bf16-mixed);
  - queries in the backbone's native instruction format: INF's own "query" prompt (as the untrained-INF baseline,
    24.48 test MRecall@100); query max length 128 in training, 256 at inference.
What differs (the backbone call): INF's Qwen2Model.forward with inputs_embeds, attention_mask, pad-adjusted
position_ids and is_causal=True (theirs: Qwen3-VL layers with mrope and their own causal mask; their backbone is causal
natively, INF is bidirectional natively, and teacher forcing needs causal attention so outputs cannot see later golds).
Gold vectors: the frozen INF index (extract_gold_emb.py), the same space retrieval searches, as in Multi3IR.
K = 1 is the matched single baseline: same code, one random gold per question per step, in_proj unused.

    python are_port.py --out checkpoints/qampari/are_port_multi_t0.01_s0 --K 5 --tau 0.01 --seed 0
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from scipy.optimize import linear_sum_assignment

MODEL_ID = "infly/inf-retriever-v1-1.5b"
# INF-Retriever's sentence-transformers "query" prompt (config_sentence_transformers.json); ST prepends it to the text
INF_QUERY_PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
R = "/scratch/hc3337/projects/autoregressive"


# ---- copied from Multi3IR multi3ir/training/baselines/finetune.py (MIT, see NOTICE.md) --------------------------------
class LoRALinear(nn.Module):
    """y = base(x) + (x A B) * alpha/r, base frozen."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / r
        for q in base.parameters():
            q.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.zeros(base.in_features, r))
        self.lora_B = nn.Parameter(torch.zeros(r, base.out_features))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.to(x.dtype)) @ self.lora_B.to(x.dtype) * self.scale
# ---- end copy ----------------------------------------------------------------------------------------------------------


class AREPort(nn.Module):
    """Multi3IR ARE (multi3ir/training/baselines/are/model.py) on INF-Retriever's Qwen2Model."""

    def __init__(self, model_id: str = MODEL_ID, lora_r: int = 16, lora_alpha: float = 16.0,
                 dtype=torch.bfloat16, causal: bool = True):
        super().__init__()
        self._dtype, self.causal = dtype, causal
        enc = transformers.AutoModel.from_pretrained(model_id, trust_remote_code=True, torch_dtype=dtype, use_cache=False)
        for p in enc.parameters():
            p.requires_grad_(False)
        self.encoder = enc
        self.embed_tokens = enc.get_input_embeddings()
        n = 0
        for layer in enc.layers:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn, name), lora_r, lora_alpha))
                n += 1
        H = enc.config.hidden_size
        self.in_proj = nn.Linear(H, H, bias=False)
        nn.init.xavier_uniform_(self.in_proj.weight)
        self.in_proj.to(dtype=dtype)
        print(f"[AREPort] LoRA on {n} linears (r={lora_r}, alpha={lora_alpha}); causal={causal}; "
              f"attn={getattr(enc.config, '_attn_implementation', '?')}", flush=True)

    def _hidden(self, emb, attn):
        """Last-layer hidden states (INF's Qwen2Model applies the final norm). Positions count real tokens only, as the
        repo's query collators do; RoPE is relative, so this equals Multi3IR's arange positions up to rounding."""
        pos = (attn.long().cumsum(1) - 1).clamp(min=0)
        return self.encoder(inputs_embeds=emb, attention_mask=attn, position_ids=pos, is_causal=self.causal).last_hidden_state

    # ---- adapted from Multi3IR ARE.forward_train / forward_infer (MIT, see NOTICE.md): _forward_layers -> _hidden ----
    def forward_train(self, input_ids, attn, pos_embs, K: int, p_sample: float = 0.0):
        """Teacher forcing on the first K-1 positives (+ scheduled sampling) -> (B, K, H) unit vectors.
        Inputs are LEFT-padded so the K outputs are the last K positions."""
        B = input_ids.shape[0]
        tok = self.embed_tokens(input_ids).to(self._dtype)
        gt = pos_embs[:, :K - 1, :].to(self._dtype)
        full_attn = torch.cat([attn, torch.ones(B, K - 1, device=attn.device, dtype=attn.dtype)], 1)
        pred = F.normalize(self._hidden(torch.cat([tok, self.in_proj(gt)], 1), full_attn)[:, -K:].float(), dim=-1)
        if p_sample <= 0:
            return pred
        with torch.no_grad():   # per-slot Bernoulli swap of the teacher input for the model's own prediction
            use_pred = (torch.rand(B, K - 1, device=attn.device) < p_sample).unsqueeze(-1)
            chosen = torch.where(use_pred, pred[:, :K - 1].to(self._dtype), gt)
        return F.normalize(self._hidden(torch.cat([tok, self.in_proj(chosen)], 1), full_attn)[:, -K:].float(), dim=-1)

    @torch.no_grad()
    def forward_infer(self, input_ids, attn, K: int):
        """Full autoregressive decode -> (B, K, H)."""
        emb, out = self.embed_tokens(input_ids).to(self._dtype), []
        for k in range(K):
            vec = F.normalize(self._hidden(emb, attn)[:, -1].float(), dim=-1)
            out.append(vec)
            if k < K - 1:
                emb = torch.cat([emb, self.in_proj(vec.to(self._dtype)).unsqueeze(1)], 1)
                attn = torch.cat([attn, torch.ones(attn.shape[0], 1, device=attn.device, dtype=attn.dtype)], 1)
        return torch.stack(out, 1)
    # ---- end adaptation ------------------------------------------------------------------------------------------------

    def trainable_state(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if "lora_" in k or k.startswith("in_proj.")}

    def load_trainable(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=False)["trainable"]
        own = self.state_dict()
        bad = [k for k in sd if k not in own]
        assert not bad, f"{path}: {len(bad)} tensors do not fit, e.g. {bad[:3]}"
        missing = [k for k in own if ("lora_" in k or k.startswith("in_proj.")) and k not in sd]
        assert not missing, f"{path}: missing {missing[:3]}"
        self.load_state_dict(sd, strict=False)
        print(f"[AREPort] loaded {len(sd)} tensors from {path}", flush=True)


def load_tokenizer(model_id=MODEL_ID):
    tok = transformers.AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def format_queries(texts):
    return [INF_QUERY_PROMPT + t for t in texts]


# ---- copied from Multi3IR multi3ir/training/baselines/are/train.py (MIT, see NOTICE.md) -------------------------------
def hungarian_infonce(q, pos, mask, tau: float):
    """q (B,K,H), pos (B,k_pad,H), mask (B,k_pad). Each query's slots are Hungarian-matched to its positives;
    every matched pair is an InfoNCE row over all positives in the batch (own unmatched ones masked out)."""
    B, K, _ = q.shape
    pos, mask = pos.to(q.device, q.dtype), mask.to(q.device)
    flat, owner, pairs, unmatched = [], [], [], []
    for b in range(B):
        own = pos[b, mask[b]]
        if own.shape[0] == 0:
            continue
        sim = (q[b] @ own.T).float()
        row, col = linear_sum_assignment((-sim).detach().cpu().numpy())
        off = sum(f.shape[0] for f in flat)
        pairs += [(b, r, off + c) for r, c in zip(row.tolist(), col.tolist())]
        unmatched += [sim[k].max().detach() for k in range(K) if k not in set(row.tolist())]
        flat.append(own)
        owner += [b] * own.shape[0]
    if not pairs:
        return q.sum() * 0.0, {"match_cos": 0.0, "unmatched_cos": 0.0}
    flat, owner = torch.cat(flat), torch.tensor(owner, device=q.device)
    bs, slots, tgt = (torch.tensor([p[i] for p in pairs], device=q.device) for i in range(3))
    qm = q[bs, slots]
    logits = (qm @ flat.T).float() / tau
    logits = logits.masked_fill((owner[None] == bs[:, None]) & (torch.arange(flat.shape[0], device=q.device)[None] != tgt[:, None]), float("-inf"))
    loss = F.cross_entropy(logits, tgt)
    with torch.no_grad():
        metrics = {"match_cos": (qm * flat[tgt]).sum(-1).mean().item(),
                   "unmatched_cos": torch.stack(unmatched).mean().item() if unmatched else 0.0}
    return loss, metrics
# ---- end copy ----------------------------------------------------------------------------------------------------------


class GoldItems(torch.utils.data.Dataset):
    """(question, rows of its gold vectors) per question; golds in file order, truncated to k_max (as Multi3IR data.py)."""

    def __init__(self, items_path, emb_path, k_max, cap=None):
        z = np.load(emb_path)
        id2row = {str(d): i for i, d in enumerate(z["ids"])}
        self.emb = z["emb"]
        self.dim = self.emb.shape[1]
        self.items = []
        for line in open(items_path):
            d = json.loads(line)
            self.items.append((d["question"], [id2row[g] for g in d["gold_ids"]][:k_max]))
            if cap is not None and len(self.items) >= cap:
                break
        print(f"[data] {len(self.items)} training questions (k_max={k_max}), {len(self.emb)} gold vectors", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def fetch(self, rows):
        return torch.from_numpy(self.emb[rows].astype(np.float32))


def collate_factory(ds, tokenizer, k_pad, query_maxlen):
    """Multi3IR are/data.py collate: a random subset of min(n, k_pad) golds in random order, zero-padded."""
    def _collate(batch):
        queries, rows_list = zip(*batch)
        tok = tokenizer(format_queries(list(queries)), padding=True, truncation=True, max_length=query_maxlen, return_tensors="pt")
        pos = torch.zeros((len(batch), k_pad, ds.dim), dtype=torch.float32)
        mask = torch.zeros((len(batch), k_pad), dtype=torch.bool)
        for b, rows in enumerate(rows_list):
            n = min(len(rows), k_pad)
            perm = torch.randperm(len(rows))[:n].tolist()
            pos[b, :n], mask[b, :n] = ds.fetch([rows[p] for p in perm]), True
        return {"input_ids": tok["input_ids"], "attention_mask": tok["attention_mask"], "pos_embs": pos, "pos_mask": mask}
    return _collate


def p_sample(step, a):
    """Multi3IR ARELightning._p_sample; step = optimizer steps done (Lightning global_step)."""
    if a.no_scheduled_sampling or step < a.ss_warmup:
        return 0.0
    return min(a.ss_max_p, a.ss_max_p * (step - a.ss_warmup) / max(1, a.ss_ramp))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(wid):  # numpy / random in loader workers (torch is seeded per worker by the DataLoader)
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def save(model, out, step, args):
    d = f"{out}/step-{step}"
    os.makedirs(d, exist_ok=True)
    torch.save({"trainable": model.trainable_state(), "step": step, "args": vars(args)}, f"{d}/adapter.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default=f"{R}/data/m3ir_port/qampari_s0_train_items.jsonl")
    ap.add_argument("--gold_emb", default=f"{R}/data/m3ir_port/qampari_s0_train_gold_emb.npz")
    ap.add_argument("--model_id", default=MODEL_ID)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--k_max", type=int, default=None, help="golds kept per question (default max(K, 8), as Multi3IR)")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--num_steps", type=int, default=5000)
    ap.add_argument("--query_maxlen", type=int, default=128)
    ap.add_argument("--cap", type=int, default=None, help="cap the training set (smoke tests)")
    ap.add_argument("--no_scheduled_sampling", action="store_true")
    ap.add_argument("--ss_warmup", type=int, default=500)
    ap.add_argument("--ss_ramp", type=int, default=2000)
    ap.add_argument("--ss_max_p", type=float, default=0.8)
    ap.add_argument("--bidirectional", action="store_true", help="INF's native attention (teacher forcing would leak)")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    k_max = args.k_max or max(args.K, 8)
    seed_everything(args.seed)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(f"{args.out}/args.json", "w"), indent=1)
    print(f"[AREPort] {vars(args)}", flush=True)

    model = AREPort(args.model_id, lora_r=args.lora_r, lora_alpha=float(args.lora_r), causal=not args.bidirectional).cuda()
    tok = load_tokenizer(args.model_id)
    ds = GoldItems(args.items, args.gold_emb, k_max, cap=args.cap)
    g = torch.Generator()
    g.manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True,
                                         pin_memory=True, collate_fn=collate_factory(ds, tok, args.K, args.query_maxlen),
                                         generator=g, worker_init_fn=_worker_init, persistent_workers=True)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"[AREPort] trainable params: {sum(p.numel() for p in params) / 1e6:.2f}M "
          f"({sorted(set(str(p.dtype) for p in params))})", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total = args.num_steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 - 0.9 * min(1.0, s / max(1, total)))
    w0 = model.in_proj.weight.detach().float().clone()

    # Plain loop = Lightning automatic optimization with accumulate_grad_batches: loss / accum per micro-batch, one
    # optimizer + scheduler step per accum micro-batches. (Lightning also steps on a short window at an epoch end;
    # here windows run across epoch ends.)
    log = open(f"{args.out}/train_log.jsonl", "a")
    step, micro, acc, t0, epoch = 0, 0, [], time.time(), 0
    model.train()
    while step < total:
        epoch += 1
        for batch in loader:
            ps = p_sample(step, args)
            ids, attn = batch["input_ids"].cuda(non_blocking=True), batch["attention_mask"].cuda(non_blocking=True)
            pos, pmask = batch["pos_embs"].cuda(non_blocking=True), batch["pos_mask"].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = model.forward_train(ids, attn, pos, K=args.K, p_sample=ps)
                loss, m = hungarian_infonce(q, pos[:, :args.K], pmask[:, :args.K], tau=args.tau)
            (loss / args.accum).backward()
            acc.append((loss.item(), m["match_cos"], m["unmatched_cos"]))
            micro += 1
            if micro % args.accum:
                continue
            lr = sched.get_last_lr()[0]
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == 1:
                a = np.array(acc)
                with torch.no_grad():
                    drift = ((model.in_proj.weight.float() - w0).norm() / w0.norm()).item()
                    bnorm = sum(mod.lora_B.float().norm().item() ** 2 for mod in model.modules() if isinstance(mod, LoRALinear)) ** 0.5
                rec = {"step": step, "epoch": epoch, "loss": float(a[:, 0].mean()), "match_cos": float(a[:, 1].mean()),
                       "unmatched_cos": float(a[:, 2].mean()), "p_sample": ps, "lr": lr, "in_proj_rel_drift": drift,
                       "lora_B_norm": bnorm, "sec": round(time.time() - t0, 1)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
            acc = []
            if step % args.save_every == 0 or step == total:
                save(model, args.out, step, args)
                print(f"[AREPort] saved step-{step}", flush=True)
            if step >= total:
                break
    print(f"[AREPort] done: {step} steps, {epoch} epochs, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
