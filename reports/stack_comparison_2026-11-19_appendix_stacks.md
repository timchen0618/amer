# Stack A (paper / AMER repro) vs Stack B (F): code-level differences

Read-only audit, 2026-11-19. Nothing was run except git, grep, jq and diff on source files and small index files.

**Path abbreviations**
- **A** = worktree `.claude/worktrees/paper-repro` (tag `paper-repro-v1` = a03c2f2).
  - Its paper-code files are byte-identical to `fe0bd78`, except `train_distributed.py` and `src/option.py` (+23 lines: `--gradient_checkpointing`, `--train_mode`). Checked with `git diff --stat fe0bd78 paper-repro-v1`.
- **B** = main checkout.
- `TI/` = `training/inf_retriever/`.
- **Type** column:
  - **R** = recipe or hyperparameter choice.
  - **S** = semantic or implementation difference that silently changes behaviour.
  - **=** = same in both stacks.

## Behaviour gap being explained

- **A, LLM query model:** multi beats single by a small margin.
  - Example: Llama-8B QAMPARI, single 24.48, multi_SS RRF 26.74. Source: A `reports/paper_repro_2026-10-23/PLAN.md:156`.
  - Absolute scores sit near or below untrained INF-Retriever (24.48).
- **A, INF-Retriever as the query model (P1/P2, paper stack):** both stay below the untrained base.
  - P1: multi RRF 23.92, single 23.54.
  - Source: `reports/objective_audit_2026-10-13/F_paper_stack_runs_2026-10-27.md`, results table.
- **B:** reaches about 33–35, but single beats multi.
  - 3-seed means: single 35.09, multi 33.27. Source: `F_paper_gap_plan_2026-10-22.md`, seed table.
- **P3 = A's recipe run inside B's code:** gets 22.98 / 21.28 (multi / single).
  - So most of the absolute gap comes from the recipe, not from code bugs.
  - The remaining code-level differences below are mainly relevant to multi-vs-single.

---

## 1. Differences table

### 1a. Query model and feedback

| # | Dimension | Stack A | Stack B | Type | Likely impact |
|---|---|---|---|---|---|
| 1 | Query backbone | LLM via `AutoModelForCausalLM.from_pretrained(base_model_id)` in fp32 (`src/model.py:2894`). LoRA r64, α16, dropout 0.1 on q/k/v/o/up/down/gate (`src/model.py:2919-2927`). | `infly/inf-retriever-v1-1.5b` (`AutoModel`, custom `modeling_qwen.Qwen2Model`), full fine-tune (`TI/src/inbatch.py:863-868`). LoRA only with `--use_lora` (`inbatch.py:1403-1424`). | R | Very large. Measured in P3 follow-up: LoRA to full FT moved lowsim +8 and query cosine 0.86 to 0.61. |
| 2 | Output head | `output_projection` = random-init `nn.Linear(hidden, 1536, bias=False)` (`src/model.py:368-374`) on `hidden_states[-1]` at the last position (`model.py:1853`). Query vectors start random, so the single baseline is also trained from scratch. | No head: the last-token `last_hidden_state` is the query vector (`inbatch.py:965, 1037`; pooling `inbatch.py:917-927`). Starts at base retriever quality (24.48 test). | R (architecture) | Very large. With INF, random-init io layers dropped B from 31 to 12.6 test (`F_paper_gap_plan`, Stage B). This sets the absolute level, and it is why A's single baseline is weak and leaves room for multi to help. |
| 3 | Fed-back vector (free running) | `input_projection(output_projection(h))`: a random-init 1536-d bottleneck, then back to hidden size (`model.py:1858`; generate `model.py:551, 567`). | Raw `h` (post-norm last hidden state) fed straight in as an input embedding (`inbatch.py:1057, 1061`; generate `inbatch.py:971`). `--fed_norm token` is off by default (`inbatch.py:846-856`). | R | Large interaction with #2. |
| 4 | Teacher-forced vector, and its scale vs the free-running vector | `input_projection(gold)` where gold is **L2-normalised** (`model.py:1859`; golds saved normalised, `data_creation/repro_build_data.py:147`). The free-running input `output_projection(h)` is **never normalised**, and the loss normalises outputs, so its norm drifts freely. Teacher and free-running inputs differ in scale. | Teacher = raw frozen-encoder doc hidden state, unnormalised (`inbatch.py:1060, 1466-1468`). Free-running = raw query hidden state from the same model family. Both live in the same un-normalised space. | **S** | Exposure-bias mismatch in A that B does not have. It grows with the norm drift of the output head. Plausibly part of why A's free-running k > 1 outputs collapse more (A pairwise cosine 0.75–0.85 vs target 0.85). |
| 5 | Attention mask | Causal, standard HF LLM with 2-D padding mask (`model.py:1851`). | **Bidirectional** by default: inf-retriever's `Qwen2Model.forward` defaults `is_causal=False` (`inbatch.py:795-802`; HF snapshot `modeling_qwen.py:358`). `--force_causal` in the named runs `S0_10k_onelabel_causal` and `S0_single_10k_2step_causal` (`TI/tools/f_queue.sh:84, 99`). | R | Measured neutral: ±0.4 test (Stage D). In bidirectional mode, prompt tokens re-attend to every fed-back vector at each step. |
| 6 | Bridge P1/P2 attention (A code, INF backbone) | `AutoModelForCausalLM.from_pretrained('infly/...')` without `trust_remote_code` loads transformers' native `Qwen2ForCausalLM`: causal, plus an lm_head that is unused (`model.py:2894`). | — | S (vs B default) | P1/P2 = causal. This matches the report's "causal attention" (`F_paper_stack_runs`, shared recipe). |
| 7 | Positions and left padding | Collator rolls right-padded rows to the left. `position_ids = cumsum(mask) - 1` (`src/dataset.py:119-129`). Generated step j gets position `len + j` (`model.py:1867-1868`). Inference: batch size 1, unpadded, default positions (`gen_ret_and_eval.py:117-128`). | Same cumsum positions (`finetuning_data.py:613-630`). Step j: `pos[:, -1:] + 1` (`inbatch.py:1068`). Inference: batch 4, left-padded (`retrieval_inf.py:304-318`). | = | Equivalent. |

### 1b. Tokenisation and prompts

| # | Dimension | Stack A | Stack B | Type | Likely impact |
|---|---|---|---|---|---|
| 8 | EOS / BOS tokens | Llama: the template contains `<\|begin_of_text\|>` and the tokenizer adds another BOS, giving two BOS tokens in both train and eval. Qwen3: none. INF bridge: the fast tokenizer's post-processor appends `<\|endoftext\|>`. | inf tokenizer `add_eos_token: true` plus post-processor: every query and passage ends with `<\|endoftext\|>` (HF snapshot `tokenizer_config.json`, `tokenizer.json` post_processor). Generated vectors are appended after EOS. Consistent between train and eval. | = | No train/test mismatch in either stack. |
| 9 | **Query prompt, train vs inference (A, LLM models)** | Train: `…\nQuery: {q}{response_template}`, no newline (`data_creation/create_input_for_contrievers.py:323`). Eval: `…\nQuery: {q}\n{response_template}` (`gen_ret_and_eval.py:142`). For Llama and Qwen3, `.strip('\n')` does not remove the inner `\n`, so **inference has an extra newline token before `<\|eot_id\|>` / `<\|im_end\|>`** that training never saw. For `inf` (P1/P2) the trailing `\n` is stripped, so no mismatch. | Train: `Instruct: Given a query, retrieve relevant passages that answer the query\nQuery: {q}` (`TI/src/finetuning_data.py:33-34, 83-84`). Eval: same default task (`retrieval_inf.py:545-548`) or the checkpoint's `query_instruct_task` (`retrieval_inf.py:71-74`). | **S (A only)** | A bug in the paper pipeline. It shifts the last-token state that seeds every generated vector. It affects A's single and multi runs alike, so absolute numbers drop. Free-running multi steps may be more sensitive. Not present in B or in P1/P2. |
| 10 | Prompt text | "Retrieve a diverse set of documents that covers multiple aspect of the query." inside the LLM chat template. Training sequence padded or truncated to 257 tokens (`create_input_for_contrievers.py:302`). | "Given a query, retrieve relevant passages that answer the query". Query max length: 512 in training (`chunk_length`), 1024 at inference (`retrieval_inf.py:278`). | R | Small. P3 used the paper prompt via `--query_instruct_task paper` (`TI/finetuning_multi_paper.py:74-93`). |

### 1c. Number of embeddings k and scheduled sampling

| # | Dimension | Stack A | Stack B | Type | Likely impact |
|---|---|---|---|---|---|
| 11 | k at train time | k = number of gold entries (5–8, **raw count, duplicates included**, `repro_build_data.py:88`). Collator keeps only the batch's majority length and **drops** the minority examples at length boundaries (`src/dataset.py:87-117`). | k = number of positives, **unique golds only**: train golds de-duplicated, 5–8 unique kept (`TI/tools/build_seed_split.py`, docstring and filter). Batches have uniform k via `GoldLengthGroupedBatchSampler`, drop_last (`finetuning_data.py:439-479`; `finetuning_multi.py:218-230`). | S (data) | See #23 on duplicate golds. |
| 12 | Batch order by k | Each epoch: `shuffle(seed=42)` then **sort by length**, read sequentially (`dataset.py:333-344`; `train_distributed.py:233-237`). Every epoch is a curriculum k = 5, 5, …, 8, 8, and all batches of one k are contiguous. | Batches grouped by k, then the batch list is **shuffled** across k each epoch (`finetuning_data.py:468-479`). Seed mixing via `finetuning_multi_paper.py:471-492`. | S (optimisation) | The sorted order gives within-epoch drift: late steps of every epoch are all k = 8, and the final checkpoint step is always a k = 8 phase. Unknown size. Worth knowing when comparing "last" checkpoints. |
| 13 | k at inference | Fixed `max_new_tokens = 5` for QAMPARI, 2 for AmbigQA (`scripts/paper_repro/eval_embed_search.sbatch:20, 26`). No stopping. | Fixed `K = 5` (`TI/tools/f_run.sh:34`; `retrieve_ckpt.sbatch:28`). No stopping (`inbatch.py:958-979`). | = | Both train with k up to 8 and test with 5. |
| 14 | Scheduled-sampling rate | `min(srm · t / T, 0.8)`, t = main steps on this process, T = `total_length·epochs // num_processes` (`train_distributed.py:153, 158, 251`). Repro used srm 1 (first runs) and srm 10 (QAMPARI seeds, `submit_seeds.sh:10`). Validation uses rate 1.0 (`train_distributed.py:368`). | `min(1, t / (frac·T))` (`finetuning_multi.py:865`), optionally capped by `--sampling_cap` (`finetuning_multi_paper.py:96-113`). `S0_10k_onelabel_causal`: frac 1, no cap, so a linear ramp 0 to 1 over 10k steps. The `cap` runs (frac 0.1, cap 0.8) equal A with srm 10. | R | Measured tie in B (cap vs no-cap within seed noise). |
| 15 | What gets sampled | Per sample, per step, Bernoulli(rate): predicted `in(out(h))` vs teacher `in(gold_j)`, where gold_j follows the shuffled gold order (`model.py:1857-1860`). Gold order shuffled per sample per batch (`dataset.py:97-102`). | Per sample, per step, Bernoulli(rate): raw `h` vs raw gold_j in shuffled order (`inbatch.py:1055-1061`; shuffle `finetuning_data.py:102-103`). Nothing fed after the last step (`inbatch.py:1052`). | = (except #4) | Same mechanism. Neither stack aligns the teacher order with the Hungarian assignment. |

### 1d. Loss, negatives and the one-gold step

| # | Dimension | Stack A | Stack B | Type | Likely impact |
|---|---|---|---|---|---|
| 16 | Hungarian loss | Normalise outputs, positives and negatives. sim/τ against the pool gathered across GPUs. `log_softmax` over the whole pool. Cost = log-prob block of this question's k golds, **detached** for `linear_sum_assignment(maximize)`. Loss = mean over matched pairs, then mean over the batch (`src/model.py:190-254`). | Identical math (`TI/src/inbatch.py:218-250`). | = | Same. Neither masks the same question's other golds from the denominator (plain Hungarian in both). |
| 17 | Cross-GPU gather | `dist_utils.varsize_gather` = plain `all_gather`, **no gradient** (A `src/dist_utils.py:64-83`). | `VarsizeGather` autograd function, with gradient (`TI/src/dist_utils.py:86-132`). | S (latent) | No effect here because doc vectors are constants or frozen in both. It would matter for a trainable doc encoder. |
| 18 | Temperature | 0.05 (`train.sbatch:29`). | 0.05 (`phaseC_train.sbatch:60`). | = | |
| 19 | Negatives | 1 **random** negative per gold, drawn with `random.Random(seed)` from the **first ~3M rows only** of the 25.86M-row `chunks_v5.tsv` (`repro_build_data.py:113-121, 149, 164-168`). Rejection only for the same title or same text (`repro_build_data.py:124-130`). No answer filter. | 1 negative per gold. Each slot is hard with p = 0.5 (`--negative_hard_ratio 0.5`, `f_queue.sh:15`; `finetuning_data.py:204-220`). Hard = base-retriever top-100 minus golds, answer-containing passages, top-skip and gold-title chunks (`TI/tools/phaseC_mine_hard_negatives.py` docstring). Random = whole-corpus sample with title, 30%-overlap and answer filters (`data_creation/sample_negatives_and_split.py:61-102`; `CLEAN_V3.md`). | R + S (data) | About 1 point (Stage D: removing HN costs about 1 dev and 1 test in B). A's negatives come from a narrow, non-representative ~12% slice of Wikipedia (possibly topically skewed), which makes them even easier. Unmeasured. |
| 20 | Pool size | Per GPU 2·B·k (B = 50), gathered over 2 GPUs. Smaller at length boundaries because of #11. | Same 2·B·k per GPU over 2 GPUs. The two GPUs can have **different k** (handled by varsize). | = | |
| 21 | One-gold step | `--mix_one_label_shuffled`: a second loader built from the same dataset, split and seed-42 shuffle/sort, consumed in lockstep (`train_distributed.py:98-103, 240-246, 277-295`). It therefore yields **the same questions as the main batch**: both handlers do an identical `shuffle(seed=42)` then sort (`dataset.py:333-344`). Each question keeps one random gold and its paired negative (`dataset.py:97-108`). Has grad clipping, **no scheduler step**. | `--one_label_step`: k = 1 view of the **current** batch, random gold j and an independent random negative (`finetuning_multi_paper.py:283-301`). Extra forward/backward/step inside the optimizer-step hook, before `scheduler.step` (`finetuning_multi_paper.py:323-359`). **No grad clipping.** | ≈ | Effectively the same. The B docstring claim that legacy used "other questions" (`finetuning_multi_paper.py:14-15`) is wrong by this reading. Measured +2 test in B (Stage B). |

### 1e. Precision, optimiser and schedule

| # | Dimension | Stack A | Stack B | Type | Likely impact |
|---|---|---|---|---|---|
| 22 | **Gradient clipping** | `clip_grad_norm_(…, max_grad_norm = 5.0)` on main and one-gold steps (`train_distributed.py:268-269, 290-291`; `train.sbatch:30`). | **None anywhere** in the training loop (`finetuning_multi.py:858-908` has no clip; grep finds no "clip" in the file). | **S** | Full FT at lr 1e-5 with no clipping. B single seed 1 **collapsed on its final update** (accuracy 1.5%, dev loss 4.59 vs 0.63; `F_paper_gap_plan`, seed section). Spikes may also add the large multi seed variance (sd up to 2). |
| 23 | Precision | `Accelerator(mixed_precision='fp16')` with GradScaler, forced in code (`train_distributed.py:45`). FSDP1 (`accelerate_fsdp_2gpu.yaml`); accelerate's FSDP fp16 default policy likely also **reduces grads in fp16** (not verified at runtime). Master weights fp32. Inference **fp32** (`gen_ret_and_eval.py:203-218`, no autocast). | bf16 autocast, fp32 master weights and AdamW state, FSDP reduce in fp32 enforced (`finetuning_multi.py:715-749, 803-808, 1051`). Frozen doc encoder in bf16 (`finetuning_multi.py:774, 1055`). Inference **fp16** via `model.half()` (`retrieval_inf.py:98-101`), unlike bf16 training. | S (minor) | B feeds raw hidden states back in fp16 at inference. There is overflow risk (the code mentions an fp16 overflow guard, `retrieval_inf.py:345`), and teacher vectors are bf16-rounded while corpus vectors are fp16. Probably small. |
| 24 | Optimiser | AdamW β (0.9, 0.98), eps 1e-6, wd 0.01 on all trainable params: LoRA plus both projections (`src/option.py:83-87`; A `src/utils.py:60-64`). | AdamW β (0.9, 0.98), eps 1e-6, wd 0.01 on the full encoder (norms and embeddings too), frozen doc copy excluded (`TI/src/options.py:96-99`; `TI/src/utils.py:147-154`). | R | |
| 25 | LR and schedule | QAMPARI lr 5e-5 (AmbigQA 2e-4), linear warmup 5%, then linear to 0 (`train.sbatch:19, 29`; A `utils.py:35-43`). Scheduler built on unsharded total steps and stepped `num_processes` times per call (accelerate default). Net effect is correct (`PLAN.md:13`). | lr 1e-5 (`f_queue.sh:163`), warmup 400 of 10k = 4%, then linear to 0 (`f_queue.sh:10`; `phaseC_train.sbatch:60`). Stepped once per step (`step_scheduler_with_optimizer=False`, `finetuning_multi.py:742`). | R | |
| 26 | Training length | 120 epochs × 288 batches ≈ 34.5k main steps, plus 34.5k one-gold steps. | 10k steps, plus 10k one-gold steps. | R | A's own step-count ablation moved cosine and RRF (`PLAN.md:173-185`). |
| 27 | Batch size and accumulation | 50 per GPU × 2 GPUs, accumulation 1. | 50 per GPU × 2 GPUs, accumulation 1. | = | |
| 28 | Train vs eval mode, dropout | `model.train()` is never called. The model trains in **eval mode**, so LoRA dropout is inactive (`train_distributed.py:208-209, 364`; `PLAN.md:128-131`). | `model.train()` (`finetuning_multi.py:759, 975`). Dropout p = 0.1 is set on `nn.Dropout` modules (`finetuning_multi.py:1074-1076`), but inf's Qwen2 has none, and attention_dropout = 0.0 in its config, so dropout is effectively 0. | = (effective) | Neither stack actually uses dropout. A's ablation showed no effect (`PLAN.md:177-182`). |

### 1f. Data and gold document vectors

| # | Dimension | Stack A | Stack B | Type | Likely impact |
|---|---|---|---|---|---|
| 29 | Training questions | Paper QAMPARI train (`train_data_gt_qampari_corpus.jsonl`), filtered to 5–8 **raw** gold slots. Questions with gold-set Jaccard ≥ 0.8 to the **531 test questions** removed (106; `repro_build_data.py:78-100`). 31,917 rows; a 10% random split (seed 42) becomes dev (`src/dataset.py:312`). | clean_v3_hn: Jaccard ≥ 0.8, normalised-question or qid matches removed against test **and the whole 1000-question QAMPARI dev release** (`data_creation/build_clean_splits.py` docstring; `CLEAN_V2.md:12, 50`). Exact duplicates dropped, train golds de-duplicated, then 5–8 **unique** golds, then a seeded 90/10 split at **record level** (`build_seed_split.py`). 22,134 train / 2,459 dev. | S (data) | Different questions (B is about 9.8k smaller and excludes more near-test items) and different gold sets (no duplicates). |
| 30 | Duplicate golds in A | Raw slots can repeat the same passage id. The duplicate is then both a matched positive and a competing pool column of identical value, which caps that pair's log-prob at log ½. | Removed. | **S** | A irreducible-loss term and a contradictory target in A. 1,776 of 26,369 pooled B questions fell below 5 golds after de-duplication (`F_paper_stack_runs`, status 2026-10-27), so repeats are common in the raw data. |
| 31 | **Gold doc vectors used in training** | Precomputed `.npy`. `SentenceTransformer('infly/…')` with `max_seq_length = 8192`, **fp32**, no prompt. Text = `title.strip() + ' ' + text.strip()` from the JSONL. Last-token pool plus Normalize module, then L2 again (`repro_build_data.py:137-147, 162`). | Computed on the fly by the frozen encoder in **bf16**, right-padded, **truncated at 512** (`--chunk_length 512`, `phaseC_train.sbatch:64`; collator `finetuning_data.py:599-606`), last-token pool, not normalised (the loss normalises). Text = `format_passage`: strip plus CSV-unquote, then title + ' ' + text (`finetuning_data.py:24-31`). | S (minor) | Both approximate the corpus encoding (next row). A differs in dtype (fp32 vs corpus fp16) and length cap (8192 vs 512; QAMPARI chunks are about 100 words, so rarely binding). B differs in dtype (bf16 vs fp16). Neither has an instruction prefix, which is correct. |
| 32 | Corpus index at retrieval | Shared `wikipedia_embeddings/qampari/shared_frozen_base_512` (`eval_embed_search.sbatch:35`). | Same index (`f_run.sh:22`). | = | The builder is not recorded. The name suggests `gen_embed_new.py --passage_maxlength 512`: pandas-parsed TSV, title + ' ' + text (`gen_embed_new.py:116` or `:70`), **fp16** (`gen_embed_new.py:213-214`), L2-normalised. Same tokenizer, so EOS is appended. |
| 33 | Random-negative text | csv.reader rows from the first 3M lines (unquoted), not stripped (`repro_build_data.py:113-121`). | CSV-unquoted and stripped (`finetuning_data.py:11-31`). | S (minor) | The old A shortcut (whitespace on golds) is fixed in both. |

### 1g. Checkpoint selection and evaluation

| # | Dimension | Stack A | Stack B | Type | Likely impact |
|---|---|---|---|---|---|
| 34 | Checkpoint selection | Lowest **dev Hungarian loss at sampling rate 1.0**, on A's 10% split, every 500 steps (`train_distributed.py:335-414`; `--save_only_improve`). QAMPARI picks landed near the end (steps 32.5–34k of 34.5k). | Highest **full-dev MRecall@100, RRF k = 5** over saved steps (`f_run.sh:98-108`); the lowest-loss step is also tested (`f_run.sh:112-115, 164-166`). Reported test = the dev-selected step. | R | Measured: the two rules agree within about 0.5 test in B (Stage B). |
| 35 | Dev-split leakage | Record-level `train_test_split`. Near-duplicate questions (same gold set) can sit in both train and dev, which biases the loss-based pick. | `build_seed_split.py` also splits at record level from the pooled clean_v3 train + dev. The union-find grouping of clean_v2 (`CLEAN_V2.md:11, 52`) is **not** preserved. | S (both) | Both selection sets are probably optimistic. Not quantified. |
| 36 | Query vectors at inference | `EmbeddingModel.generate`, batch size 1, fp32, no normalisation; saved raw (`gen_ret_and_eval.py:66-71, 668`). | `generate` in fp16, then L2-normalised (`retrieval_inf.py:321-345`). | = | Per-vector inner-product ranking does not depend on query norm, and both fusions use ranks only. |
| 37 | Search and fusion | IndexFlatIP over 16 file shards, top 500 per vector, merged by score (`scripts/paper_repro/search.py`). Round-robin (dedup) and RRF Σ 1/(r + 1 + 60) (`scripts/paper_repro/score.py:29-42`). | `--n_docs 500 --num_shards 16` (`retrieve_ckpt.sbatch:75-76`). RRF Σ 1/(60 + r), r from 1 (`fusion_eval.py:66-72`; `retrieval_inf.aggregate_rrf:247`). | = | Identical formula. |
| 38 | MRecall@100 | Paper `eval_retrieve_docs` / `score_mrecall`: all clusters hit, or ≥ topk hits when clusters exceed topk (A `src/eval_utils.py:18-28, 122-197`). | Same rule on ids (`fusion_eval.py:53-63`; `eval.py`). Calibrated identical on 3 models (`F_paper_stack_runs`, calibration lines: 24.48 / 32.39 / 30.32). | = | Same scorer. |
| 39 | Test set | 531 questions from `data/questions/qampari_dev_question_only_5_to_8_ctxs.jsonl`; gold from `diverse_response/…/dev_data_gt_qampari_corpus_5_to_8_ctxs.jsonl` (`score.py:16-18`). | `data/amer_data/eval_data/qampari.jsonl` (`f_run.sh:26`). | = | Verified identical question text and order (jq diff). |
| 40 | **"Low-sim" vs "large third" subsets** | `data/qampari_5_to_8/large_distance_indices_inf.txt`: **177** questions, thresholds computed **on the 531 test questions themselves** (`score.py:18`; builder `analysis/group_by_distance.py`, data_name `qampari_5_to_8`). | `data/qampari/test531_large_distance_indices_inf.txt`: **168** questions, thresholds computed on the paper's **1000-question** file, then mapped to the 531 by question text (`fusion_eval.py:8-10, 34`; `inference_fusion_2026-10-15.md:9-10`). | **S (eval)** | **Different subsets.** Large: 165 shared, 12 only in A, 3 only in B. Small (A 177 vs B 180): 173 shared, 4 / 7 unique. Same run, different number: S0_single s2500 = 16.38 A-lowsim vs 15.48 B-large. Cross-stack "lowsim" comparisons are not like for like (about 1 point of drift, 1 question ≈ 0.6 points). |

---

## 2. Bridge worktree `f-paper-inf` (tag `f-paper-inf-v1`) vs `paper-repro-v1`

**Branch point.** Branched from 84c0fc2, before `--train_mode`. So the diff shows `--train_mode` "removed" and the paper-repro figures and seed scripts absent. Neither is a real change.

**Real changes:**
1. `--valid_path`: an external dev set replaces the 10% split.
   - `DataHandler.use_external_dev`, `src/dataset.py` (+9 lines); `train_distributed.py` (+8 lines after the one-gold handler); `src/option.py`.
   - P2 trains on all of `--train_path`.
2. Exact float asserts on `loss_mask.mean().sum() == output_len` became `abs(...) < 1e-4` across `src/model.py`. No change to any computation.
3. New launchers under `scripts/f_inf/`:
   - `train.sbatch`: the paper recipe with `--model_id infly/inf-retriever-v1-1.5b`, lr 5e-5, srm 1, 120 epochs.
   - `eval.sbatch`: `--base_model_type inf`, k = 5.
   - The data builder adds an `inf` LM.
   - Effects:
     - prompt = `Instruct: Retrieve a diverse set…\nQuery: q` with no chat template. Train and eval are consistent for `inf` (see #9);
     - causal native `Qwen2ForCausalLM` (#6);
     - random-init io projections on an INF backbone whose output already lives in doc space.

---

## 3. Top suspected causes of the different behaviour, ranked

### 1. Random-init input/output projections plus LoRA plus lr 5e-5 (A) vs headless full fine-tune at lr 1e-5 (B)
- Explains the absolute gap and most of the multi-vs-single sign flip.
- **Code:**
  - A `src/model.py:368-374` (random projections), `:2919-2927` (LoRA), `train.sbatch:19`.
  - B `inbatch.py:965/1037` (no head), `f_queue.sh:163` (lr 1e-5).
- **Evidence:**
  - B with random-init io layers: 31 → 12.6 test (Stage B).
  - P3 (A recipe in B code): 22.98 / 21.28, below the untrained base 24.48. P3 with full FT: lowsim +8, cosine 0.86 → 0.61.
  - In A every query vector starts random, so the single baseline is weak. That leaves room for multiple, diverse queries to help (A multi > single). In B, single starts from a strong retriever that multi has to match.

### 2. Teacher vs free-running input scale mismatch in A (#4)
- A feeds `input_projection(unit-norm gold)` under teacher forcing but `input_projection(unnormalised output_projection(h))` when free running. The loss normalises outputs, so the output norm is unconstrained.
- B feeds both from the same un-normalised hidden space.
- **Code:** A `model.py:1858-1859`, `repro_build_data.py:147`; B `inbatch.py:1057-1061`.
- **Why it matters:** it silently changes what scheduled sampling teaches. It probably raises exposure bias and step-to-step collapse in A, worst at sampling rate 1.0, which is also A's selection metric.
- **Status:** unmeasured. Logging `‖output_projection(h)‖` would test it cheaply.

### 3. Train vs inference prompt mismatch in A for Llama and Qwen3 (#9)
- An extra `\n` before the assistant header at inference only.
- **Code:** `create_input_for_contrievers.py:323` vs `gen_ret_and_eval.py:142`.
- **Scope:** affects every A LLM result, single and multi; not P1/P2 and not B. It perturbs the seed state of all generated vectors.
- **Status:** unmeasured. Re-embedding one checkpoint's test queries with the training prompt would settle it.

### 4. No gradient clipping in B (#22) vs clip 5.0 in A
- **Code:** `finetuning_multi.py:858-908`; A `train_distributed.py:268-269`.
- **Evidence:** B single seed 1 collapsed on its last update. Multi test sd up to 2.0 over seeds, while single's is 0.2.
- **Why it matters:** instability can mask or invert small multi-vs-single differences.

### 5. Data differences (#29-#30, #19)
- A keeps duplicate golds: irreducible loss and contradictory targets.
- A uses random negatives from the first ~3M corpus rows only.
- B uses 50% mined hard negatives and a stricter leak filter (1000-question dev release too).
- **Measured:** hard negatives about +1 in B (Stage D); the P1 vs P2 data swap gave 1.3–4.5. Duplicate golds and negative-slice effects are unmeasured.

### 6. Evaluation-subset mismatch (#40)
- A's "lowsim" (177, test-internal thresholds) and B's "large third" (168, thresholds from the 1000-question file) overlap on only 165 questions.
- Low-sim / large-third claims compared across stacks carry about 1 point of definitional drift on top of seed noise.
- **Evidence:** S0_single 16.38 vs 15.48 on the same retrievals.

### 7. Minor or neutral, listed for completeness
- Causal vs bidirectional attention: measured tie.
- Sampling schedule cap vs linear: tie within seed noise.
- Batch-order curriculum in A (k sorted within each epoch, #12): unmeasured.
- Precision: A fp16 train / fp32 inference vs B bf16 train / fp16 inference.
- Doc-vector dtype and length cap (#31).
- Non-differentiable gather in A (#17): inert here.
- One-gold step: effectively the same questions in both (#21).
- Selection rule: measured agreement within 0.5.
- Record-level dev splits in both (#35).
