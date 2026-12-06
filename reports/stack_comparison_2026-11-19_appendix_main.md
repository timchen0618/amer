# main vs paper-repro-v1: what the AMER repro ran, and what main has today

Read-only investigation, 2026-11-19. Refs: `main` = e13ce32. `paper-repro-v1` = annotated tag accb54a pointing to commit **a03c2f2**. `fe0bd78` = paper stack. `f-paper-inf-v1` = tag 134583a pointing to commit 2961967.

## TL;DR

- **The repro changed very little code on top of fe0bd78.** Only `train_distributed.py` and `src/option.py` changed: `--gradient_checkpointing` and `--train_mode`, both off by default. The rest of the repro is new files: `data_creation/repro_build_data.py` (all the data fixes) and `scripts/paper_repro/*`. `src/model.py`, `src/dataset.py`, `src/utils.py`, `src/eval_utils.py`, `src/retrieval_utils.py` and `gen_ret_and_eval.py` are byte-identical to fe0bd78.
- **The runs used the code in the tag.** wandb metadata in the worktree records commits 84c0fc2, fcd3f34, 13cae0b, 59b710f, b9ab954 and 60ff081. All of these are ancestors of a03c2f2, and the training code is identical across them, apart from `--train_mode` (off) arriving in 59b710f. The worktree has no uncommitted source changes, only regenerated `.pyc` files.
- **The repro cannot be rerun from main.** Main is missing:
  - `scripts/paper_repro/` (all 16 files);
  - `data_creation/repro_build_data.py`;
  - the `--gradient_checkpointing` and `--train_mode` flags (argparse would reject `train.sbatch`);
  - `gen_ret_and_eval.py --data_name/--training_data_name/--retriever/--save_embeddings` (argparse would reject `eval_embed_search.sbatch`).
- **Main also changes training math.** `train_distributed.py` on main forces `mixed_precision='bf16'`, where fe0bd78 and the repro use `'fp16'` (commit f8c274b). `EmbeddingModelSSVariableLeftPad` and the loss classes it uses are still on main and are semantically identical, apart from comments and prints.
- **The F stack on main matches fsdp-clean-recipe.** The only difference is a new `tools/README.md` (fe7526c). `f-paper-inf-v1` is not the F stack: it is a fork of paper-repro at 84c0fc2 and contains no `training/inf_retriever/`.
- **Docs:** `reports/README.md` and REPORT.md correctly point to tag `paper-repro-v1`. Main's root `CLAUDE.md` and `README.md` still document a `gen_ret_and_eval.py` / `scripts/run_retrieval.sh` workflow that does not work on main. Details in section (d).

---

## Which files the AMER repro touched

These were found by tracing `scripts/paper_repro/*` at a03c2f2 and their imports.

- **`train.sbatch`.** Runs `accelerate launch --config_file scripts/paper_repro/${ACC_CFG:-accelerate_fsdp_2gpu.yaml} train_distributed.py ... --model_type EmbeddingModelSSVariableLeftPad ... --gradient_checkpointing` (train.sbatch:26-38). It hardcodes `W=.claude/worktrees/paper-repro`.
  - `train_distributed.py` imports `src.dataset`, `src.model` (`load_model`, `save_model_distributed`), `src.utils` and `src.option`.
  - `src/model.py` imports `src.dist_utils`.
  - `src/dataset.py` imports `data_creation.create_input_for_contrievers`.
- **`eval_embed_search.sbatch`.** Runs `python gen_ret_and_eval.py --data_name --training_data_name --split dev --retriever inf --dev_data_path --use_gpu --num_shards 16 --base_model_id --adapter_path --linear_checkpoint_path --base_model_type --max_new_tokens --round_robin_percentage 1.0 --top_k_per_query 500 --top_k 500 --inference_modes all --output_path --save_embeddings` (lines 28-31).
  - It then runs `scripts/paper_repro/search.py`, which imports `src.retrieval_utils` (`Indexer`, `index_encoded_data`) through `PAPER_CODE=$W`.
  - `gen_ret_and_eval.py` imports `src.model`, `src.dataset`, `src.utils` and `src.retrieval_utils`.
- **`eval_score.sbatch`.** Runs `scripts/paper_repro/score.py`, which imports `src.eval_utils.eval_retrieve_docs` (through `PAPER_CODE`).
- **`search_old_index.sbatch`.** Runs `search.py` against the old 21M index.
- **`build_embed.sbatch` and `build_hf.sbatch`.** Run `python data_creation/repro_build_data.py {embed|hf}`, which imports `data_creation/create_input_for_contrievers.py` ("paper code, unchanged").
- **Plot scripts** (`fig_stats.py`, `plot_figs.py`, `plot_seed_*.py`) are standalone and import no repo code.
- **`eval.py` was not used by the repro.** `score.py` calls `src/eval_utils.eval_retrieve_docs` directly. It is listed below anyway.

## (a) File-by-file table

| File | In repro (a03c2f2) | On main (e13ce32) | Identical? | Key semantic differences (main relative to repro) |
|---|---|---|---|---|
| `train_distributed.py` | yes (= fe0bd78 + 21 lines) | yes | **No** | (1) **`mixed_precision='bf16'`** (main:46). Repro and fe0bd78 use `'fp16'` (repro:45). Changed in f8c274b. The Accelerator kwarg overrides the `fp16` in the accelerate yaml, so this changes the training precision and drops the fp16 GradScaler. (2) The per-layer `--gradient_checkpointing` block (repro:133-149) and the `--train_mode` `model.train()` calls (repro:207-208, 403-404) are removed. (3) a795fc2 added the `--train_doc_encoder` branch (`load_model_doc_enc` from `src/model_train_enc.py`) and an unconditional import of `src/model_train_enc.py` (exists on main). The default path still calls the same `load_model`. Otherwise the same: data loading, schedule-sampling rate, mix_one_label, saving. |
| `src/option.py` | yes (fe0bd78 + 2 flags) | yes | **No** | **`--gradient_checkpointing` and `--train_mode` are missing** (repro option.py:74-75). The rest is comment removal from f36a454. All defaults are unchanged. |
| `src/model.py` | yes (= fe0bd78, 3048 lines) | yes (1991 lines) | **No** | Rewritten in **f36a454** (upstream version merged in). **Removed classes:** `ContrastiveLossWoSeq`, `HungarianContrastiveLossWoSeq` (and the `*_woseq` loss options), `EmbeddingModelFixed`, `EmbeddingModelSSAddQ`, `EmbeddingModelSSAvgQ`, `EmbeddingModelNoLinear`. **Kept, and identical once comments and prints are stripped:** `HungarianMSELoss`, `ContrastiveLoss`, `HungarianContrastiveLoss`, `EmbeddingModel` (except the woseq elifs), `EmbeddingModelSS`, `EmbeddingModelSSVariable`, **`EmbeddingModelSSVariableLeftPad`** (main:974), `...DocEncTrained`, `...PredLength`, `EmbeddingModelDual`. **Behaviour changes:** (i) in `load_model`'s full-FT branch with an adapter (`train_lora=False`, `adapter_path` set), main un-comments `for param in model.parameters(): param.requires_grad = True` (main:1879-1883; commented out at repro:2934-2938). Training does not hit this path (LoRA, `--adapter_path None`). `gen_ret_and_eval` (`train_lora=False` plus an adapter) does hit it, but inference runs under `no_grad`, so outputs do not change. (ii) `save_model_distributed/single` drop the `EmbeddingModelNoLinear` guard. (iii) **`load_model` still references the deleted classes** (main:1895, 1904, 1906, 1912), which gives a NameError only if one of those model types is requested. |
| `src/dataset.py` | yes (= fe0bd78) | yes | No (comments only) | f36a454 removed comments only. Collators, `DataHandler` and `load_embeddings_dataset` are unchanged in code. |
| `src/utils.py` | yes (= fe0bd78) | yes | No (comments only) | Two commented lines removed. f36a454 had left `<<<<<<<` conflict markers in this file, fixed in 383567b. |
| `src/dist_utils.py` | yes | yes | **Yes** | — |
| `src/retrieval_utils.py` | yes (= fe0bd78) | yes | No (additive) | Main adds `aggregate_sharded_results` and `load_index` (26646d5, c9e1b9e), removes the `import torch` lines and comments. `Indexer` and `index_encoded_data` (the functions `search.py` uses) are unchanged in code. |
| `src/eval_utils.py` | yes (= fe0bd78) | yes | No (minor) | `eval_retrieve_docs_for_repeats` and the sklearn/nltk/beir imports are removed. The "Average number of retrieved documents" print is removed. The `LoggingHandler` is replaced by a `StreamHandler` (c6e9a4e). **`eval_retrieve_docs` (the paper scorer `score.py` uses) is unchanged in code.** |
| `gen_ret_and_eval.py` | yes (= fe0bd78) | yes | **No (rewrite)** | Rewritten in **f36a454**. **Removed CLI args:** `--data_name`, `--training_data_name`, `--retriever`, `--save_embeddings`, `--google_api`, `--aggregate_start_idx/--aggregate_end_idx`. **Added:** `--corpus_path`, `--embeddings_path`, `--embedding_model_dim` (main:382-388). The corpus and index paths are no longer derived from `data_name` (`{root}/wikipedia_chunks/chunks_v5.tsv`, `{embeddings_root}/inf/qampari_embeddings/*`), so they must be passed explicitly; the defaults are `/path/to/...`. There is no `--save_embeddings`, so query vectors cannot be dumped to `.npy` and retrieval is skipped; the repro relied on that dump. The `pred_length` model-type branch is removed (always `'EmbeddingModel'`, main:160). The prompt template moved into `get_instruction()` (main:80) with the same strings. The base-model-id/type assertions, `main_test_google` and timing CSV are removed. `evaluate_loop` / `model.generate` are unchanged. |
| `eval.py` | yes (= fe0bd78), **not used by the repro** | yes | **No (rewrite)** | 57bfa97: the CLI is now `--data_path/--input-file/--topk`. `get_data_mapping`, the `--data-type`, `--root` and reranking options are removed. |
| `data_creation/create_input_for_contrievers.py` | yes | yes | **Yes** | — |
| `data_creation/repro_build_data.py` | yes (new in b2749df) | **MISSING** | — | All data fixes live here: stripped golds, QAMPARI/AmbigQA test-leak filter, seeded negatives, HF build. |
| `src/__init__.py` | yes | yes | Yes | — |
| `scripts/paper_repro/` (16 files: `train.sbatch`, `eval_embed_search.sbatch`, `eval_score.sbatch`, `search_old_index.sbatch`, `build_embed.sbatch`, `build_hf.sbatch`, `search.py`, `score.py`, `accelerate_fsdp_2gpu.yaml`, `accelerate_ddp_2gpu.yaml`, `submit_seeds.sh`, `resubmit_seeds_1109.sh`, `fig_stats.py`, `plot_figs.py`, `plot_seed_div.py`, `plot_seed_perf.py`) | yes | **all MISSING** | — | Only the report (`reports/paper_repro_2026-10-23/`) was copied to main (2b6ae7c). |
| `src/__pycache__/*.pyc` | tracked in fe0bd78/repro | deleted on main | — | Irrelevant. They show up as modified in the worktree because Python regenerated them. |

## (b) Commit timeline

### Ancestry note

fe0bd78 ("torch initial commit", 2026-03-26) is a root commit, the local snapshot. Main's history is:

```
fe0bd78 -> 335b164 "add baseline" -> f36a454 "merge upstream and local updates"
                                      (second parent c362b6f = upstream GitHub history, 2025)
```

So `git log fe0bd78..main -- <files>` also lists about 60 2025 upstream commits (fe74dac to c7c7c06). Those came in through the f36a454 merge, and their net effect is the f36a454 content. `--ancestry-path` gives the meaningful post-fe0bd78 list below.

### fe0bd78 → paper-repro-v1 (a03c2f2), branch paper-repro

| Commit | Date | Change | Code impact |
|---|---|---|---|
| b2749df | 10-23 | `data_creation/repro_build_data.py` (strip golds, test-leak filter, seeded negatives). First `accelerate_fsdp_2gpu.yaml` (FSDP1, fp16, no offload, no AC), `train.sbatch` (batch 50/GPU, srm 1), `search.py`, `score.py`, `build_embed.sbatch`. | Data and scripts only |
| 2ef86ff | 10-25 | FSDP `fsdp_activation_checkpointing: true`, `expandable_segments`, GPU memory log. `build_hf.sbatch`, `eval_embed_search.sbatch`, `eval_score.sbatch`. | Scripts only. Used only by smoke runs. |
| 84c0fc2 | 10-26 00:32 | **`--gradient_checkpointing`**: per-layer `torch.utils.checkpoint(use_reentrant=False)` on each decoder layer, plus `config.use_cache=False` (train_distributed.py +14, option.py +1). FSDP AC turned back off. `train.sbatch` always passes `--gradient_checkpointing`. `ACC_CFG` switch, DDP yaml (unused). | Memory only. Verified: `EmbeddingModelSSVariableLeftPad.forward` never passes or uses `past_key_values`, it re-runs the full prefix every step (repro model.py:1826-1858). So turning the cache off and recomputing does not change outputs. The model stays in eval mode, so there is no dropout RNG. |
| 5799734 | 10-28 | `search_old_index.sbatch` and an index option in the scorer | Scripts |
| fcd3f34 | 10-29 | Account `torch_pr_152_echoi` | Scripts |
| 13cae0b | 11-01 | `fig_stats.py`, `plot_figs.py` | Plots |
| 59b710f | 11-01 | **`--train_mode`** ablation: `model.train()` each epoch and after each validation, and HF checkpointing disabled to avoid double checkpointing (train_distributed.py +7, option.py +1) | Off by default. Used only by the `*_trainmode` ablation runs. |
| fdb9a97, 0534360 | 11-03 | eval: `single_*` means 1 embedding; `SEED` env var | Scripts |
| 5b0b2a8 | 11-06 | No `--partition`/`--constraint`; `--gres=gpu:h200:N` | Scripts |
| b9ab954 | 11-06 | `submit_seeds.sh` | Scripts |
| 60ff081 | 11-09 | `resubmit_seeds_1109.sh` (quota-outage resubmits) | Scripts |
| 89b2c92, a142633 | 11-12 | 3-seed plots | Plots |
| aba3dd4, a03c2f2 | 11-12 / 11-19 | REPORT/PLAN/figures; REPORT names the tag | Docs |

Net code diff fe0bd78 → a03c2f2 outside new files is only `train_distributed.py` (+21 lines) and `src/option.py` (+2). Both additions are gated by flags whose default is the paper's behaviour.

### Main commits since fe0bd78 that touched the repro files

These come from `--ancestry-path`, with blob hashes checked at each commit.

| Commit | Date | Files | What changed |
|---|---|---|---|
| 335b164 | 03-26 | (none of these) | "add baseline" |
| **f36a454** | 03-26 | `src/model.py`, `gen_ret_and_eval.py`, `src/dataset.py`, `src/option.py`, `src/utils.py`, `src/retrieval_utils.py`, `src/eval_utils.py`, `eval.py`, `train_distributed.py` (1 blank line), plus about 43 files in total | **Merge of the upstream (GitHub, 2025) history with fe0bd78. Upstream's "stripped" versions won** (`eval.py` at f36a454 = upstream c362b6f blob). model.py: deleted classes listed in (a) and un-commented `requires_grad=True` in the full-FT adapter branch. gen_ret_and_eval.py: CLI rewrite listed in (a). dataset/option: comments only. utils.py: **left conflict markers**. **No change to the math of `EmbeddingModelSSVariableLeftPad`, `HungarianContrastiveLoss`, `ContrastiveLoss`, the collators or the scheduler.** |
| 383567b | 03-26 | `src/utils.py` | Removed the conflict markers (fix) |
| a795fc2 | 04-03 | `train_distributed.py` | `--train_doc_encoder` path (`src/model_train_enc.py`), `launch.py`. Default path unchanged. |
| **f8c274b** | 04-06 | `train_distributed.py` | **`mixed_precision='fp16'` → `'bf16'`**. This is the one training-math change on main for the paper stack. |
| 57bfa97, 26646d5 | 04-29 | `eval.py`, `src/retrieval_utils.py` | eval CLI rewrite; `load_index` / `aggregate_sharded_results` added |
| c6e9a4e (via PR #2 ae80cf2) | 09-24 | `src/eval_utils.py` | Imports and dead-function cleanup; scorer unchanged |
| c9e1b9e | 10-02 | `src/retrieval_utils.py` | `aggregate_sharded_results(top_k=...)` |
| c67d885 (PR #3) | 11-19 | (none of the paper-stack files) | Merge of fsdp-clean-recipe; touched `training/inf_retriever`, `retrieval_inf.py`, `src/inference_utils.py` |
| fe7526c | 11-19 | (none of the paper-stack files) | READMEs; 25 root scripts moved to `archive/`, including `run_eval.sh` (the paper's eval launcher, which `eval_embed_search.sbatch` mimics) and `launch.py` |
| 2b6ae7c | 11-19 | reports only | Copied the paper-repro report, plan and figures |
| a07d31f, e13ce32 | 11-19 | PLAN.md | Status lines |

## (c) Can the AMER repro rerun from main? **No.**

Exact blockers, in pipeline order:

1. **Data build.** `data_creation/repro_build_data.py` is missing. It holds all four data fixes, and without it the training and dev sets cannot be rebuilt. `build_embed.sbatch` and `build_hf.sbatch` are missing too.
2. **Training launcher.** `scripts/paper_repro/train.sbatch` and `accelerate_fsdp_2gpu.yaml` are missing. They also hardcode `W=.claude/worktrees/paper-repro`.
3. **Training flags.** `--gradient_checkpointing` and `--train_mode` are not in main's `src/option.py`.
   - `train.sbatch` always passes `--gradient_checkpointing`, so argparse fails with "unrecognized arguments".
   - Dropping the flag is not an option either: the PLAN/REPORT record that 8B at 50/GPU OOMs without checkpointing.
4. **Training precision differs.** Main's `train_distributed.py:46` is `mixed_precision='bf16'`; the repro and the paper used `'fp16'`. A rerun on main would not match even with the flags restored.
5. **Query-embedding step.** `eval_embed_search.sbatch` passes `--data_name`, `--training_data_name`, `--retriever` and `--save_embeddings`. None of these exist in main's `gen_ret_and_eval.py`, so argparse fails. Without `--save_embeddings` the separate full-index `search.py` → `score.py` flow cannot get its `.npy` query vectors.
6. **Search and scoring scripts.** `search.py`, `score.py`, `eval_score.sbatch`, `search_old_index.sbatch` and the seed drivers are missing.
   - The library code they import would still work on main: `src.retrieval_utils.Indexer/index_encoded_data` and `src.eval_utils.eval_retrieve_docs` are unchanged in code.
   - So restoring these scripts from the tag and pointing them at main's `src/` would score the same.

**What does survive on main:**
- `EmbeddingModelSSVariableLeftPad` (main `src/model.py:974`), its losses, `load_model` for LoRA with `adapter_path=None`, the collators, `DataHandler`, the scheduler and `set_optim`.
- `create_input_for_contrievers.py` and `dist_utils.py`, which are identical.

**The supported way to rerun** is still REPORT.md's instruction: check out tag `paper-repro-v1` (the worktree `.claude/worktrees/paper-repro` sits at exactly a03c2f2).

## (d) Risks and mismatches

1. **Main's docs describe a workflow that is broken on main.**
   - Root `CLAUDE.md` ("Retrieval & Evaluation (Real Data)") shows `python gen_ret_and_eval.py --data_name ambiguous_qe ...`. Main's `gen_ret_and_eval.py` has no `--data_name`, so the command fails.
   - `README.md` (around lines 163-164) says to "Run `gen_ret_and_eval.py` ... See `scripts/run_retrieval.sh`". On main, `scripts/run_retrieval.sh` runs `retrieval_inf.py` (the INF-Retriever/F stack) on a `checkpoints/enc_trained_qampari_...standard_org_q...` checkpoint, not `gen_ret_and_eval.py`.
   - `README.md:189` references `scripts/eval.sh`, which does not exist on main.
   - None of the README, CLAUDE.md or `scripts/single_run.sh` mention that main trains in bf16, unlike the paper's fp16, or that paper reproduction needs the tag.
   - Correct pointers: `reports/README.md:12` ("Code: tag `paper-repro-v1`"), REPORT.md:3, and PLAN.md:9-10 ("HEAD versions of these files are rewrites and cannot rerun the paper").
2. **Stale comment in the tag.** `scripts/paper_repro/train.sbatch:10` says "fe0bd78 train_distributed.py, unchanged". Since 84c0fc2 the file has the (math-neutral) `--gradient_checkpointing` block, which `train.sbatch` always enables, and since 59b710f it also has `--train_mode`. This is cosmetic, but a reader could take it as zero code change.
3. **Repro vs fe0bd78, beyond the documented fixes.** I found no undocumented math change. The only training-code deltas are:
   - per-layer non-reentrant checkpointing plus `use_cache=False`. This is math-neutral because the model is in eval mode (no dropout) and the LeftPad forward never uses a KV cache.
   - optional `--train_mode`, which was off for all headline runs.

   The rest are launch-config differences that PLAN/REPORT already document: batch 50×2 GPUs instead of the paper's 8×4, srm 1 or 10, FSDP without param offload, fp16 (kept as in the paper).

   One subtle point: 2ef86ff briefly used FSDP activation checkpointing, but only smoke jobs (2076xxxx-2094xxxx) ran under it. Every real run starts at 84c0fc2 or later (see item 6).
4. **Main `load_model` has dangling class references** (`EmbeddingModelNoLinear`, `SSAddQ`, `SSAvgQ`, `Fixed`; main model.py:1895/1904/1906/1912), and it re-enables `requires_grad=True` for all params when `train_lora=False` and an adapter is given (main:1879-1883). The paper/repro LoRA configs are unaffected. Any full-FT-from-adapter run on main now trains all base weights; at fe0bd78 that loop was commented out.
5. **F stack (Q4).**
   - **Main vs fsdp-clean-recipe:** for `training/inf_retriever/`, `src/inference_utils.py`, `retrieval_inf.py`, `retrieval_base.py`, `gen_embed_new.py`, `eval.py` and `src/retrieval_utils.py`, the only difference is `training/inf_retriever/tools/README.md` (+55, fe7526c). PR #3's merge c67d885 equals its fsdp side (5cf48e8) for all these paths.
   - **The qwen3-retriever merge 5cf48e8** (inside fsdp-clean-recipe, 11-19) changed `retrieval_inf.py` and `src/inference_utils.py` after most F runs. For INF-Retriever checkpoints, where `opt` has no `retriever` and defaults to `"inf"`, behaviour is unchanged: still `.half()`, last-token pooling, the same instruct format, and the same multi-query path.
     - The new code paths are Nemotron/Qwen3-only, plus the opt-in `--embed_only` / `--load_query_embeddings`.
     - `is_multi` replaces `use_finetuned and model._is_multi_query`, which is equivalent when a model is loaded.
     - `finetuning_multi_paper.py` and `training/inf_retriever/src/{inbatch,options,finetuning_data,utils}.py` were not changed by that merge.
   - **`f-paper-inf-v1` (2961967) is not the F stack.** It is paper-repro at 84c0fc2 plus 0ada99e: INF-Retriever as the query LM on the paper stack, `--valid_path`, and a model.py assert tolerance (`|diff|<1e-4`, "no computation changed"). It has no `training/inf_retriever/`. None of its changes, nor `scripts/f_inf/`, are on main either; reports/README.md correctly cites the tag for it.
6. **Which code the repro runs used (Q5).**
   - **Worktree state.** `git -C .claude/worktrees/paper-repro status` shows only modified tracked `src/__pycache__/*.pyc` plus untracked `wandb/` and `data_creation/__pycache__/`. There are no source diffs vs a03c2f2 and no stashes.
   - **wandb metadata.** 72 `wandb-metadata.json` files in the worktree record these commits (start times UTC):

     | Commit | Runs | Which runs |
     |---|---|---|
     | 84c0fc2 | 26 | All seed-0 runs, 10-26 to 10-28 |
     | fcd3f34 | 3 | 10-30 srm10 resubmits |
     | 13cae0b | 1 | — |
     | 59b710f | 5 | trainmode / b64 / e188 ablations |
     | b9ab954 | 32 | Seed 1/2 runs |
     | 60ff081 | 5 | 11-09/10 resubmits |

     All six commits are ancestors of a03c2f2. `train_distributed.py`/`option.py` differ among them only by the `--train_mode` flag (off unless requested). Run logs confirm `gradient_checkpointing=True` in the seed-0 runs, for example `paper_repro_data/logs/train_repro_llama-8b_ambiguous_qe_single_20945978.out`.
   - **Conclusion:** the tag captures the run code. The only caveat is that wandb does not record a dirty flag. Current cleanliness plus the commit records make uncommitted edits at run time unlikely, but they cannot be proven.
7. **Shared checkout (`main`, Q4).** It has no tracked modifications. Untracked items: `paper_repro_data/` (repro outputs, data only), `f_paper_data/`, `berds_eval/`, `large_scale/`, `debugging_images/` and some `reports/objective_audit_2026-10-13/*` files. None of them shadows tracked code used by either stack.
