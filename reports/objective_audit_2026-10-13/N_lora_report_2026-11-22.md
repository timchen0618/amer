# LoRA instead of full fine-tuning: inf-retriever, Nemotron, Qwen3 (session N, 2026-11-22)

Branch `lora-study` (worktree `.claude/worktrees/n-nemotron`, built on main, not merged).
Companion reports: `N_nemotron_final_report_2026-11-15.md`, `N_qwen3_final_report_2026-11-19.md` (the full fine-tuning
runs this study is compared with).

## Question

Do the single / multi results hold when the query encoder is trained with LoRA instead of full fine-tuning? One single
and one multi per retriever, with one recipe shared by all three:

- multi = linear scheduled sampling (`--loss_fn hungarian --one_label_step`, k = 5);
- hard negatives mined by each retriever's own base model (inf: `clean_v3_hn_s0`, Nemotron: `clean_v3_hn_s0_nemo`,
  Qwen3: `clean_v3_hn_s0_qwen3`);
- inf causal (`--force_causal`), Nemotron bidirectional, Qwen3 causal by design.

Wave 1 runs both LoRA learning rates (1e-5, 5e-5). Wave 2 adds learned projection layers (`--io_proj`, identity init:
singles get the output layer only, `--io_proj_mode out`; multis get input + output layers) at the lr that won the
wave-1 multi on dev (5e-5 for all three).

## Setup shared by every run

- `--use_lora`: r 64, alpha 16 (scale 0.25), dropout 0.1, on the query encoder's q/k/v/o/gate/up/down projections
  (inf and Qwen3: 196 linears; Nemotron: 112). Document encoder frozen. The projection layers (wave 2) are trained in
  full.
- S0 split, `--negative_hard_ratio 0.5`, 10k steps, temperature 0.05, `--one_label_step`, F's `f_run.sh` pipeline (keeps
  the top 2 checkpoints by full dev; tests those plus the last step).
- Global batch 100. Multis on 2 H200 x 50, except the Qwen3 multis; all singles and the Qwen3 multis on 1 H200 x 100
  (same global batch and gathered negative pool). Torch's low-GPU-utilization policy cancelled the 2-GPU LoRA singles
  and the 2-GPU Qwen3 multis (after 2.3-7.5 h); they were rerun from scratch on 1 GPU.
- Selection and metric as in the companion reports: test at the dev-selected step (full S0 dev, 2459 questions),
  MRecall@100; multi fused with RRF (c = 60) over the k = 5 lists. Thirds = large / small distance thirds of test
  (168 / 180 questions; one question = 0.6 / 0.56 points), from `tools/fusion_eval.py`. A difference under 2 points is
  a tie.
- **Gap** = multi large third - single large third, same retriever and same setting (lr, projection layers).

## Results

| # | retriever | mode | setting | step | dev | test | large / small | gap |
|---|---|---|---|---|---|---|---|---|
| | **Base, no training** | | | | | | | |
| 1 | inf | - | base | - | - | 24.48 | 8.93 / 41.11 | |
| 2 | Nemotron | - | base | - | 11.79 | 18.64 | 5.36 / 36.67 | |
| 3 | Qwen3 | - | base | - | 8.13 | 6.40 | 1.19 / 15.00 | |
| | **Wave 1: LoRA, lr 1e-5** | | | | | | | |
| 4 | inf | single | causal | 2000 | 34.69 | 26.18 | 8.33 / 43.89 | |
| 5 | inf | multi | causal, linear | 6000 | 34.53 | 25.42 | 8.33 / 42.78 | **0.0** |
| 6 | Nemotron | single | | 7000 | 33.75 | 20.90 | 7.14 / 37.22 | |
| 7 | Nemotron | multi | linear | 10000 | 29.69 | 16.76 | 5.36 / 30.00 | **-1.8** |
| 8 | Qwen3 | single | | 4000 | 20.46 | 9.98 | 1.19 / 23.33 | |
| 9 | Qwen3 | multi | linear | 9000 | 18.42 | 7.91 | 0.60 / 17.78 | **-0.6** |
| | **Wave 1: LoRA, lr 5e-5** | | | | | | | |
| 10 | inf | single | causal | 8000 | 36.64 | 25.99 | 8.33 / 44.44 | |
| 11 | inf | multi | causal, linear | 10000 | 36.64 | 25.05 | 8.93 / 42.22 | **+0.6** |
| 12 | Nemotron | single | | 6000 | 35.30 | 20.90 | 6.55 / 37.22 | |
| 13 | Nemotron | multi | linear | 7000 | 30.54 | 18.64 | 5.95 / 33.33 | **-0.6** |
| 14 | Qwen3 | single | | 5000 | 21.63 | 10.36 | 1.79 / 23.33 | |
| 15 | Qwen3 | multi | linear | 9000 | 19.97 | 6.97 | 1.79 / 15.56 | **0.0** |
| | **Wave 2: LoRA lr 5e-5 + projection layers** | | | | | | | |
| 16 | inf | single | causal, output layer | 10000 | 37.01 | 26.74 | 10.71 / 43.33 | |
| 17 | inf | multi | causal, linear, input + output layers | 4000 | 35.71 | 26.55 | 8.93 / 43.33 | **-1.8** |
| 18 | Nemotron | single | output layer | 9000 | 43.35 | 27.31 | 14.88 / 43.89 | |
| 19 | Nemotron | multi | linear, input + output layers | 6000 | 38.10 | 22.98 | 11.90 / 35.00 | **-3.0** |
| 20 | Qwen3 | single | output layer | 10000 | 22.61 | 8.66 | 2.38 / 17.78 | |
| 21 | Qwen3 | multi | linear, input + output layers | 8000 | 20.66 | 8.66 | 0.60 / 17.78 | **-1.8** |

Full fine-tuning counterparts (same recipe; from the companion reports and F's runs):

| retriever | mode | setting | test | large / small | gap |
|---|---|---|---|---|---|
| inf | single | causal | 35.22 | 25.00 / 49.44 | |
| inf | multi | causal, linear | 32.77 | 25.00 / - | 0.0 |
| inf | multi | causal, linear, input + output layers | 34.27 | 25.00 / - | 0.0 |
| Nemotron | single | Nemotron HN | 35.40 | 25.60 / 49.44 | |
| Nemotron | multi | linear, Nemotron HN | 31.83 | 22.02 / 44.44 | -3.6 |
| Qwen3 | single | Qwen3 HN | 16.01 | 13.69 / 25.56 | |
| Qwen3 | multi | linear, Qwen3 HN | 13.75 | 12.50 / 20.56 | -1.2 |

## Findings

1. **LoRA is far below full fine-tuning.** Best LoRA test vs full FT: inf 26.74 vs 35.22, Nemotron 27.31 vs 35.40,
   Qwen3 10.36 vs 16.01. Without projection layers, LoRA gains over the untrained model are small: inf +1.5 test,
   Nemotron +2.3, Qwen3 +4.0.
2. **Plain LoRA does not move the large third.** Rows 4-15 stay at the base level (inf 8.3-8.9 vs base 8.93; Nemotron
   5.4-7.1 vs 5.36; Qwen3 0.6-1.8 vs 1.19). All gains come from the small third. Full FT lifts the large third to 25 / 26
   / 14.
3. **So the gaps are uninformative under plain LoRA.** Rows 5, 7, 9, 11, 13, 15 have gaps of -1.8 to +0.6, all ties,
   but only because neither single nor multi moves the large third off the floor.
4. **The projection layers are the only lever that moves the large third.** Nemotron single +8.3 over the best plain
   LoRA single (14.88 vs 6.55), inf single +2.4 (10.71 vs 8.33). Nemotron's multi also rises (11.90 vs 5.95), but less
   than its single, so its gap is -3.0, close to the full-FT Nemotron gap (-3.6). For Qwen3 the layers do not help:
   single 8.66 test / 2.38 large, multi 8.66 / 0.60, both at the base level (gap -1.8, a tie).
5. **Learning rate is a tie.** 1e-5 vs 5e-5 differ by under 2 test points everywhere. The multi dev scores picked 5e-5
   for all three (inf 36.64 vs 34.53, Nemotron 30.54 vs 29.69, Qwen3 19.97 vs 18.42); for Qwen3, test favours 1e-5
   (7.91 vs 6.97), within noise.
6. **Dev does not track test well.** Example: the Nemotron single at lr 5e-5 scores 25.42 test at step 2000 but 20.90 at
   the dev-selected step 6000. Several runs' best test step is not the dev-selected one (`RUN DONE` lines).

## Caveats

- LoRA dropout (0.1) is active during training (the trainer calls `model.train()`).
- Retrieval loads LoRA checkpoints without peft (the nli env has none): plain model + unmerged LoRA linears
  (`_LoRALinear` in `src/inference_utils.py`, commit 699bd2f). This is exact; logs print
  `[lora] N LoRA linears (scale 0.25) on the query encoder, unmerged`.
- The Nemotron base corpus was re-embedded for this study; base Nemotron reproduces 18.64 test.
- Singles and the Qwen3 multis ran on 1 GPU, the other multis on 2 GPUs, always with the same global batch.

## Files

- Queue: `training/inf_retriever/tools/l_queue.sh` (commits 409ba6f, 8467bb1, 600df40, 63d51b8). Launch:
  `tools/n_launch.sh <suffix> <inf|nemotron|qwen3> "<flags>"` with `N_LR`, `N_DATA_ROOT`, `N_1GPU`.
- Run logs: `results/phaseC/clean_v3_n_qampari_*lora*.driver.out`; retrieval under
  `results/phaseC/full/qampari/clean_v3_n_qampari_*lora*`.
- Base Nemotron retrieval: `results/phaseC/full/qampari/nemotron_base/`.
