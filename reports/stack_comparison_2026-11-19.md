# AMER repro vs F: why the results differ, and main vs the repro code (2026-11-19)

Read-only investigation; no code changed. Detailed agent reports with a 40-row diff table and file:line
citations: `stack_comparison_2026-11-19_appendix_stacks.md` and `stack_comparison_2026-11-19_appendix_main.md`
(next to this file).

Stack A = paper code (`fe0bd78`) as run by the AMER repro (tag `paper-repro-v1`, worktree `.claude/worktrees/paper-repro`):
LoRA LLM query model, random-init linear input/output projections, precomputed frozen INF document vectors.
Stack B = F (`training/inf_retriever/finetuning_multi_paper.py` on main): INF-Retriever itself as the query model,
full fine-tuning, frozen document encoder, no projection layers.

## 1. The two result sets on a common scale

QAMPARI test (531 q), full 25.86M index, MRecall@100, multi with RRF over k = 5. All runs use the same test file,
question order, index and scorer (calibrated: the two scorers give identical numbers on base / S0_single / S0_multi).

| Run | Code | Query model / recipe | Single | Multi (RRF) | Multi − single |
|---|---|---|---|---|---|
| Untrained INF-Retriever | – | – | 24.48 | – | – |
| Repro Llama-1B (3 seeds) | A | paper recipe | 13.94 | 17.45 | **+3.5** |
| Repro Qwen3-4B (3 seeds) | A | paper recipe | 14.31 | 17.89 | **+3.6** |
| Repro Llama-3B (3 seeds) | A | paper recipe | 19.08 | 19.27 | +0.2 |
| Repro Llama-8B (3 seeds) | A | paper recipe | 24.04 | 25.36 | +1.3 |
| P1 (R's data) | A | INF, paper recipe | 23.54 | 23.92 | +0.4 |
| P2 (S0 data) | A | INF, paper recipe | 21.09 | 22.60 | +1.5 |
| P3 (S0 data) | **B** | INF, paper recipe | 21.28 | 22.98 | +1.7 |
| P3 full FT, lr 1e-5 | B | INF, paper recipe but full FT | 21.09 | 21.28 | +0.2 |
| P3 full FT + HN | B | same + hard negatives | 19.96 | 22.03 | +2.1 |
| F base (3 seeds) | B | INF, F recipe | **35.09** | 33.27 | **−1.8** |
| N: Qwen3-Emb-0.6B | B | F recipe | 18.27 | 14.88 | −3.4 |
| N: Nemotron-1B | B | F recipe | (see N report) | | negative |

What the table shows:

1. **No paper-recipe model beats the untrained retriever.** Every repro LLM, and INF itself trained with the paper
   recipe (P1–P3), ends up at or below 24.48. The same holds on AmbigQA: repro singles are 60–66 (full index) and the
   paper's own numbers are 58–63 on the old index, while untrained INF scored 72.55 there in the Oct-2 grid. AMER's
   gains appear in a regime where the single-query baseline is weaker than the off-the-shelf retriever.
2. **The code stack is not the cause; the recipe is.** P2 (paper code) and P3 (F code), with the same recipe and data,
   give the same picture (single 21.1 / 21.3, gain +1.5 / +1.7). Moving from the paper recipe to F's recipe on F's
   code takes single from 21 to 35 and flips the sign of the gain.
3. **It is not only "a weak single leaves room for multi".** N's Qwen3-Embedding single is weak (18.3) under the F
   recipe, and multi is still 3.4 below it. Every F-recipe run is negative and every paper-recipe run is positive,
   whatever the base model.
4. **AmbigQA is where AMER robustly reproduces (+1.5 to +4.1, p ≤ .002 for all four LMs), but F has never run
   AmbigQA with its current recipe.** The only F-family AmbigQA numbers are the Oct-2 joint-encoder grid (older code,
   k = 2, round robin), where single led by 0.6–3.2. F's QAMPARI-only study tests the dataset on which even the repro
   is fragile (3B and 8B not significant).

## 2. What differs between the recipes (ranked by measured or likely impact)

| # | Paper recipe (A, and P1–P3) | F recipe (B) | Evidence |
|---|---|---|---|
| 1 | **Random-init** linear input + output projections around the LM | No projections (or identity-init `--io_proj`) | F Stage B: `--io_proj_init random` drops F multi from 31 to **12.62** test (28.26 dev). This alone explains why paper-recipe INF falls below base: the random output layer throws away INF's pretrained embedding space. |
| 2 | LoRA r64, lr 5e-5 | Full fine-tuning, lr 1e-5 | P3: LoRA → full FT moves low-sim +8 and query cosine 0.86 → 0.61, all ±1. |
| 3 | 120 epochs (~26–34k steps), dev-**loss** selection | 10k steps, dev-**retrieval** (MRecall) selection | Not isolated. |
| 4 | Random negatives only, 1 per gold, drawn from the **first ~3M of 25.86M** corpus rows, no answer filter (`repro_build_data.py:113-121`) | 50% mined hard negatives plus whole-corpus random negatives with answer filtering | HN ≈ +1 in B, ~0 under LoRA. The narrow-slice negatives are unmeasured. |
| 5 | All gold counts; **duplicate golds kept** (`repro_build_data.py:88`). A repeated passage is both target and competitor, so that pair's log-prob is capped at log ½ | 5–8 *unique* golds (S0) | P1 vs P2 (data only, paper code): R's data +1.3–4.5. |
| 6 | Gradient clipping 5.0 (`train_distributed.py:268, 290`) | **No clipping** anywhere (`finetuning_multi.py` loop, which `_paper` reuses) | F single seed 1 collapsed on its last update (test 0.00). F multi seed sd up to 2.0. Not a sign flip, but it adds noise of the gap's size. |
| 7 | fp16 autocast | bf16 | Likely small. |
| 8 | Causal LM; sampling cap `min(m·t/T, 0.8)` | Bidirectional or causal; linear 0 → 1 or cap | Both measured as ties in F (Stage D, cap vs no-cap). |

Same in both: Hungarian loss math, temperature 0.05, cross-GPU gathered in-batch pool, AdamW betas/eps/wd,
batch 50 × 2, k = 5 at inference, RRF formula, scorer, index, test file. Dropout is inactive in both: A trains in eval
mode, and INF's Qwen2 has attention dropout 0.

## 3. Silent code issues found (not recipe choices)

1. **Train/inference prompt mismatch in stack A (Llama and Qwen3-4B runs only, i.e., the paper and all 24 repro LLM
   runs).** Training data is built with `...Query: {q}{response_template}` (`data_creation/create_input_for_contrievers.py:323`,
   used unchanged by `repro_build_data.py:184`). Inference uses `...Query: {q}\n{response_template}`
   (`gen_ret_and_eval.py:142` at the tag). The `.strip('\n')` only strips the ends, so every test query gets an extra
   newline token before `<|eot_id|>` / `<|im_end|>` that the model never saw in training. It hits single and multi
   alike, so it shifts absolute numbers more than the gap. INF (P1/P2) is unaffected (empty response template) and so
   is F. **Cheapest test:** re-embed one repro checkpoint's test queries with the training prompt (inference only).
2. **Teacher-forced vs free-running input scale in A.** Teacher forcing feeds `input_projection(unit-norm gold)`
   (`src/model.py:1859`; golds normalised in `repro_build_data.py:147`). Free running feeds
   `input_projection(output_projection(h))` un-normalised (`model.py:1858`). The loss normalises outputs, so their
   norm can drift. B feeds both from the same space. Unmeasured; logging the output-projection norm would test it.
3. **"Low-sim third" ≠ "large third".** The repro's low-sim (177 q) uses quantiles on the 531 test questions
   (`data/qampari_5_to_8/large_distance_indices_inf.txt`, via `scripts/paper_repro/score.py:18`). F's large third
   (168 q) maps the 1000-question file's thresholds onto test (`data/qampari/test531_*`, via `fusion_eval.py:34`).
   Overlap: 165 shared, 12 only in A, 3 only in B. The same retrieval scores 16.38 on A's subset and 15.48 on B's.
   Cross-stack low-sim comparisons carry about 1 point of definitional drift.
4. **The legacy one-gold step uses the *same* questions as the main batch.** In `train_distributed.py` the main and
   one-label `DataHandler`s are built from the same dataset, split identically, and both call
   `length_aware_shuffle()` (shuffle seed 42 + length sort) every epoch, so they step in lockstep. The one-label
   collator only shuffles golds and keeps the first. F's `--one_label_step` (same batch, one gold) therefore matches
   the paper. The docstring at `finetuning_multi_paper.py:14-15` and N's `--one_label_shuffled` ("other, randomly drawn
   questions") describe behaviour the paper never had. N's finding that the "legacy step" widens the gap is about a
   variant, not the paper's step.

## 4. Main vs the code that ran the AMER repro

- **The repro barely changed fe0bd78.** Only `train_distributed.py` (+21 lines: `--gradient_checkpointing`,
  `--train_mode`, both math-neutral or off) and `src/option.py` (+2 flags). `src/model.py`, `src/dataset.py`, `utils`,
  `eval_utils`, `retrieval_utils` and `gen_ret_and_eval.py` are byte-identical to fe0bd78. The data fixes live in the new
  file `data_creation/repro_build_data.py`, and the launchers in `scripts/paper_repro/*` (16 files).
- **The runs used the tagged code.** wandb metadata in the worktree records commits 84c0fc2, fcd3f34, 13cae0b,
  59b710f, b9ab954 and 60ff081, all ancestors of `paper-repro-v1`. The worktree has no uncommitted source changes.
  (wandb does not record a dirty tree, so uncommitted edits at run time are unlikely but not provable.)
- **Main cannot rerun the repro.** The paper-repro branch was never merged; only its report was copied.
  1. `repro_build_data.py` and every `scripts/paper_repro/*` file (train/embed/search/score/seed drivers) are missing.
  2. Main's `train_distributed.py`/`option.py` lack `--gradient_checkpointing` and `--train_mode`. `train.sbatch`
     always passes the former, and 8B at batch 50 does not fit without it.
  3. **Main's `train_distributed.py:46` trains in bf16 (commit f8c274b); the paper and repro use fp16.** This is the one
     training-math difference.
  4. Main's `gen_ret_and_eval.py` was rewritten in f36a454: `--data_name`, `--training_data_name`, `--retriever` and
     `--save_embeddings` are gone, and the repro's eval script passes all four.
  5. `src/model.py` was rewritten in f36a454, but `EmbeddingModelSSVariableLeftPad` and its losses are unchanged
     in math. `load_model` still names deleted classes (main `src/model.py:1895-1912`).
- **Docs on main point to the wrong code.** CLAUDE.md shows `gen_ret_and_eval.py --data_name ...` (fails on main).
  README ~163 says `scripts/run_retrieval.sh` runs gen_ret_and_eval (it runs the F stack's `retrieval_inf.py`), and
  README:189 names a nonexistent `scripts/eval.sh`. Only `reports/README.md:12` and REPORT.md:3 say "use the tag".
- **The F stack on main is what F ran.** It differs from fsdp-clean-recipe only by a tools README. The qwen3 merge
  touched `retrieval_inf.py` / `inference_utils.py` only on non-INF or opt-in paths. `f-paper-inf-v1` (P1/P2) is a fork
  of paper-repro plus `--valid_path` and tolerant asserts. None of it is on main.
- Minor: `scripts/paper_repro/train.sbatch:10` says "fe0bd78 train_distributed.py, unchanged", which is stale
  (checkpointing block added, math-neutral).

## 5. Suggested next steps (cheapest and most decisive first)

1. **Prompt fix check (inference only):** re-embed test queries of one repro checkpoint per LM with the training
   prompt and rescore.
2. **Find the factor that flips the sign.** Start from P3 (F code, paper recipe, gain +1.7) and move one factor at a
   time toward F: identity-init or no projections (top suspect), then 10k steps + dev-retrieval selection, then data
   (unique golds, whole-corpus negatives). Each step needs a multi + single pair.
3. **Run F's current recipe on AmbigQA** (single + multi, a few seeds). That is where the paper's claim holds most
   strongly, and F has never tested it.
4. Add gradient clipping (5.0) to F as a stability control before reading more 1–2-point gaps. Report both thirds
   definitions, or switch to one.
5. If reproducibility from main matters: merge `repro_build_data.py` + `scripts/paper_repro/` as a self-contained
   `paper_repro/` package pinned to the fe0bd78 model code (or keep the tag), restore fp16 for that path, and fix the
   README/CLAUDE.md pointers.

## 6. Follow-up (2026-11-20): feedback-norm mismatch measured

Inference-only, on saved repro checkpoints (seed 0); scripts in the session scratchpad (`fednorm/measure.py`,
`search_score.sbatch`). Regenerated vectors match the saved repro vectors (cosine 1.0), and the base rows below reproduce
REPORT.md exactly.

Norm of what the LM receives as the next input token (mean over test questions; per step range):

| Checkpoint | Teacher gold → LM | Own prediction → LM | Prompt token embeddings |
|---|---|---|---|
| 1B QAMPARI AMER (mult. 10) | 1.77 | 9.5–11.9 | 0.87 |
| 1B AmbigQA AMER | 1.31 | 29–36 | 0.86 |
| 1B QAMPARI always-predicted | 0.68 | 21–25 | 0.87 |
| 3B QAMPARI AMER | 2.06 | 15–20 | 1.00 |
| Qwen3-4B QAMPARI AMER | 1.34 | 52–55 | 0.95 |
| 8B QAMPARI AMER | 1.99 | 19–31 | 0.47 |
| 8B AmbigQA AMER | 1.42 | 52–56 | 0.46 |
| 8B QAMPARI always-predicted | 1.00 | 38–40 | 0.47 |

Retrieval when the prediction is rescaled to unit norm before it is fed back (inference only; MRecall@100 full index,
RRF; base → unit):

| Checkpoint | All | Low-sim | Query cosine |
|---|---|---|---|
| 1B QAMPARI AMER | 18.64 → 12.43 | 10.17 → 7.34 | 0.77 → 0.72 |
| 1B QAMPARI always-predicted | 13.94 → 12.24 | 6.78 → 3.39 | 0.64 → 0.43 |
| 3B QAMPARI AMER | 19.96 → 16.57 | 13.56 → 9.04 | 0.76 → 0.76 |
| Qwen3-4B QAMPARI AMER | 18.27 → 11.68 | 11.30 → 4.52 | 0.77 → 0.81 |
| 8B QAMPARI AMER | 25.24 → 25.24 | 19.77 → 15.82 | 0.69 → 0.92 |
| 8B QAMPARI always-predicted | 22.79 → 23.35 | 14.12 → 14.12 | 0.60 → 0.76 |
| 1B AmbigQA AMER | 64.09 → 59.73 | 53.45 → 47.64 | 0.92 → 0.46 |
| 8B AmbigQA AMER | 70.01 → 69.04 | 57.45 → 57.09 | 0.89 → 0.77 |

- The fed-back prediction is 6–40× the norm of the teacher input and 10–100× a normal token embedding, in every model.
- The trained models depend on it: unit-norm feedback at inference costs 3–7 points for 1B/3B/Qwen and up to 4 on 8B
  low-sim. The large-norm self-feedback is a learned input channel, not noise on top of a working model.
- F has no such channel (teacher and prediction are both raw INF hidden states of the same scale), which is one more
  structural difference between the stacks. Whether the channel is what lets AMER beat single needs a training-time
  test (normalise the fed-back prediction during training too).
