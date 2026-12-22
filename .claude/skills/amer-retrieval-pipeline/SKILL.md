---
name: amer-retrieval-pipeline
description: Use when generating corpus embeddings, running retrieval, or evaluating MRecall/Recall for a checkpoint in this repo's training/inf_retriever/ pipeline (gen_embed_new.py -> retrieval_inf.py -> eval.py) — for finetuned AMER checkpoints (frozen or joint doc encoder) or non-finetuned baselines (stella/inf-retriever/Qwen/NV-Embed/iterative_retrieval).
---

# AMER embed -> retrieve -> eval pipeline

## Overview

Three scripts, always in this order: `gen_embed_new.py` (or `gen_embed.sbatch`
array job) embeds the corpus -> `retrieval_inf.py` searches it per query ->
`eval.py` scores the result against gold. All three must run via
`sbatch`/`srun`, never directly on the login node (container startup +
loading multi-GB files/checkpoints is memory-heavy enough to hang it).

## Which branch applies?

```
Is the checkpoint's doc encoder frozen (EmbeddingModelFrozenDocEnc*,
--freeze_doc_encoder was set at training time)?
  YES -> reuse existing embeddings (below). Never re-embed.
  NO (joint-trained, EmbeddingModelDocEncNoProj*) -> must re-embed for
       THIS checkpoint specifically (its doc encoder differs from base).
  UNSURE -> check the checkpoint's saved opt.freeze_doc_encoder (load the
       .pth, inspect opt) or ask the user. Don't guess — embedding with
       the wrong corpus silently produces a real but meaningless score.

Is it a non-finetuned baseline (stella/inf-retriever/Qwen/NV-Embed/
iterative_retrieval passed directly as --model_name_or_path)?
  -> same as frozen: embed once with the base weights, reuse forever.
```

**Check before loading a multi-GB checkpoint:** look up `freeze_doc_encoder`
in `checkpoints/<dataset>/<run>/opt.txt`. `True` is frozen, `False` is joint.
Load the `.pth` only if `opt.txt` is missing.

**Before reusing existing embeddings, confirm they're actually
checkpoint-specific and current**, not stale from some other checkpoint
that happened to reuse the same directory name. Cheap check: the
embeddings directory's file mtimes should be *at or after* the
checkpoint's own `best_model/checkpoint.pth` save time (`ls -la` both). If
the embeddings predate the checkpoint, they're stale — don't reuse them.

**Frozen / baseline (reuse):** point `--passages_embeddings` at the shared
set. For QAMPARI with INF-Retriever that is
`wikipedia_embeddings/qampari/shared_frozen_base_512/*` (full 25.86M corpus).
Check what exists for other datasets before assuming — don't regenerate.

**Joint (fresh embed required):** use the 32-way **parallel array job**
pattern (`gen_embed.sbatch`, submitted with `--account=torch_pr_152_echoi`
because its header names a removed account: `--array=0-31`, `NUM_SHARDS=32`
matching one shard per array task, ~808K passages/shard for the
~25.86M-passage corpus). Keep `NUM_SHARDS=32`: with 2 shards, each ~40GB file
exceeds the job's time limit and later runs retrieval's FAISS GPU index out
of memory.

Full corpus embeddings are ~75GB per checkpoint (32 shards); a joint-trained
checkpoint itself is ~8.7GB. **Check `myquota` before starting** — `df -h`
shows cluster-wide free space, not this account's actual quota, and this
account's `/scratch` is often nearly full. If quota is tight, list the
embeddings of already-scored checkpoints and ask the user before deleting
them; the analysis needs only the results JSONL and the logs.

## Retrieval: `--max_new_tokens` (k) is required for multi-query checkpoints

`retrieval_inf.py` dispatches on the checkpoint's saved
`opt.training_mode`: `!= 'standard_org_q'` means multi-query, and it calls
`model.generate()` to produce `k = args.max_new_tokens` embeddings per
query, merged across k via `--agg_func`. Pass `--agg_func rrf` for headline
numbers; the code's default is `round_robin`. **There is no safe
default for k** — it's an empirical, per-dataset choice, and the script
raises `ValueError` if you omit `--max_new_tokens` for a multi-query
checkpoint rather than silently guessing. Known values as of this writing:

| Dataset | k (`--max_new_tokens`) |
|---|---|
| QAMPARI | 5 |
| AmbigQA | 2 |

For any other dataset, ask the user: a wrong k gives plausible but invalid
scores.

Single-query checkpoints (`training_mode == 'standard_org_q'`) never need
`--max_new_tokens` — passing it is harmless but meaningless.

## Eval

`eval.py --data_path <dataset>.jsonl --topk 100 10 --input-file
<retrieval_output>.jsonl` — CPU-bound, fast (well under a minute), but has
historically been launched with an unnecessary GPU allocation in this
repo's scripts (`srun --gres=gpu:h200:1 ...`), which only adds queue wait.
Submit it as a CPU job: no `--gres` and no `--partition`.

**AmbigQA / AmbigQA-2docs need `--no-gold-id`; QAMPARI must not have it.**
AmbigQA's gold passages are grouped per answer without an `id` field, so
without the flag `eval.py` crashes with `KeyError: 'id'` in
`src/eval_utils.py` (`gold_ids_per_cluster = [doc['id'] ...]`).
`scripts/eval/eval_ambignq.sh` sets it via `has_gold_id=false`;
`scripts/eval/eval_qampari.sh` doesn't pass it.

## Common mistakes

- **Confusing generation-time vs. retrieval-time `--num_shards`.** They are
  different parameters with different meanings: at generation
  (`gen_embed_new.py`) it's how many pieces to split the corpus into when
  writing embedding files (use 32, matching convention). At retrieval
  (`retrieval_inf.py`) it's how many *groups* of already-written files to
  load into memory at once (throttles peak RAM/VRAM; e.g. 16 with 32 files
  on disk loads 2 files per group) — it does not need to match the file
  count and is not a bug if it doesn't.
- **Trusting a Monitor's error-grep right after resubmitting to the same
  `#SBATCH --output=` path.** A stale error from the *previous* failed run
  can still be sitting in that file when the new job is still `PENDING`
  (state check, not just log content, disambiguates this).
- **Assuming a full-precision on-disk size from a truncated `ls`.** Always
  `ls`/`du` the *actual* directory before trusting a file count derived
  from a partial listing.
