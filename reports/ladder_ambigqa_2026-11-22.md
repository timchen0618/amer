# P3 → F ladder (QAMPARI) and F recipe on AmbigQA: final results

Runs 2026-11-20 → 2026-11-22. The plan and its reasoning are in `reports/stack_comparison_2026-11-19.md` (§5–6).
All 16 planned runs finished; there were two cluster kills, both handled.

## Summary

1. **The ladder recovers F from P3.** P3 multi scores 22.98, rung c 31.07 (dev-selected), and F's base runs 32.39
   (3-seed mean, dev-selected). Rung c sits inside the seed range of F's own identity-io_proj runs (30.70–34.27).
   Rung c single (35.97) equals F's identity-io_proj single (35.97).
2. **One change does almost all the work: full fine-tuning (lr 1e-5) with identity-initialised io_proj layers.**
   It gives +6.2 overall and about +10 on the low-sim and large subsets (e → b). It only works with identity init:
   - P3 full FT with random init scores 21.28.
   - Rung b, the same run with identity init, scores 30.51. The two runs differ only in `io_proj_init`, plus a clip
     that fires on 2% of updates.
   Under LoRA, nothing on the ladder moves multi past 24.3, which is below the untrained retriever (24.48).
3. **Clipping, hard negatives and the schedule do nothing measurable.**
   - Clipping: under LoRA, clip 5.0 fires on 0.09% of updates; on full FT, 2–4%, all early in training.
   - Hard negatives: b → d, +0.6.
   - Schedule: 10k steps with dev-retrieval selection vs 26.5k steps with dev-loss selection, d → c, ±0.4.
4. **The sign of multi − single flips at rung a, and the cause is the single model.** P3 is +1.7. At rung a, identity
   init lifts single from 21.28 to 25.80, which leaves multi 2.3 behind. The two P3 singles differ only in
   `io_proj_init`, so a random-init output projection was handicapping AMER's single baseline.
   - From rung a onward, multi − single on the full test set is negative at every rung (−1.1 to −4.9).
   - On the low-sim and large subsets, multi leads the best-dev-loss singles by about 3. It ties or trails the
     final-step singles and F's driver-selected singles.
5. **Dev-loss selection undersells full-FT singles.** Their dev loss bottoms out at 9.5k–10.5k of 26.5k steps. The
   final checkpoint is +0.8–1.1 better overall and +3–5 on the hard subsets. For multi runs, dev-loss selection picks
   a checkpoint near the end, as in AMER.
6. **AmbigQA, F recipe, 3 seeds.**
   - Multi beats single with round-robin merging in all three seeds: +1.1 overall, +1.8 low-sim. With RRF the gap is
     about 0 (+0.1 / +0.2).
   - Every trained checkpoint (73.0–75.3) is below the untrained INF-Retriever (77.39 test, 81.6 dev). Training
     hurts already at the first checkpoint (step 300).
   - The base number was checked: the same script reproduces the QAMPARI base exactly (24.48).
   - AmbigQA is still the one place where multi beats single. But under both recipes, AMER's and F's, the trained
     models fall below the off-the-shelf retriever.

## Setup

- **Model and index.** Query model INF-Retriever-v1-1.5B. Frozen document encoder; full 25.86M-passage index
  (`shared_frozen_base_512`). Metric: MRecall@100.
- **QAMPARI test.** 531 questions, plus two subsets: low-sim (177) and F's large third (168). Multi produces 5 query
  vectors, merged by round-robin (RR) or RRF. Single produces 1 vector (RR = RRF).
- **AmbigQA.** Dev 500 and test 827 questions; multi produces 2 vectors.
- **Code.** Worktree `.claude/worktrees/ladder`, which is main 46a66fa (gradient clipping, `--max_grad_norm` /
  `--log_grad_norm`, committed) plus uncommitted tools in `training/inf_retriever/tools/ladder/`.
- **Eval.** `qemb_eval.sbatch` embeds queries with the ladder's `retrieval_inf.py`, runs top-500 search with the
  paper-repro `search.py` and scores with `lscore.py` (paper scorer + AmbigQA dev + F's large third). Outputs are in
  `results/ladder/<run>/{dev,test}/{scores.json,qsim.json,qv/}`. The pipeline reproduces F's recorded numbers exactly
  (32.77 multi RRF, 35.22 single, QAMPARI base 24.48).
- **Seeds.** Seed 0 for the ladder. The multi − single sign never changed between rungs b, d and c, so the planned
  extra seeds were not needed.

## A. Ladder on QAMPARI (seed 0)

Each rung moves from P3 (paper recipe on F's code) one step toward F.
- Rungs a, e, b, d use the paper's schedule: 26.5k steps (≈ AMER's epochs), eval every 500, keep the lowest dev loss.
  The paper's 1-gold step and sampling cap 0.8 also apply.
- Rung c uses F's driver: 10k steps, keep the best full-dev retrieval.
- io_proj layers are kept on every rung; from rung a on they are identity-initialised.

### Multi (5 vectors)

| rung | change vs previous rung | lr | RR all | RRF all | RRF low-sim | RRF large | query cos | updates clipped |
|---|---|---|---|---|---|---|---|---|
| P3 | paper recipe: random-init io_proj, LoRA r64 | 5e-5 | – | 22.98 | – | – | 0.86 | – (no clip) |
| a | io_proj identity-init | 5e-5 | 22.79 | 23.54 | 12.99 | 12.50 | 0.841 | – (logged, never > 5) |
| e | + clip 5.0 on both updates | 5e-5 | 23.92 | 24.29 | 14.69 | 14.29 | 0.846 | 0.09% |
| b | LoRA → full FT | 1e-5 | 26.93 | 30.51 | 23.73 | 24.40 | 0.646 | 1.96% |
| d | + hard negatives 0.5 | 1e-5 | 26.37 | 31.07 | 24.29 | 25.00 | 0.646 | 2.57% |
| c | F schedule: 10k steps, dev-retrieval selection (step 9k) | 1e-5 | 27.50 | 31.07 | 25.99 | 26.19 | 0.718 | 3.71% |
| c @ 10k | (final step) | | 26.74 | 31.45 | 25.42 | 25.60 | 0.685 | |
| *P3 full FT* | *P3 with full FT, lr 1e-5 (random init)* | 1e-5 | – | *21.28* | – | – | *0.61* | – |
| *F base, seed 0 (step 9k)* | *no io_proj, no clip* | 1e-5 | *30.70* | *32.77* | *24.86* | *25.00* | *0.754* | – |
| *F base, 3 seeds, dev-selected* | | | | *32.39* (31.64–32.77) | | | | |
| *F identity io_proj, 2 seeds, dev-selected* | *= rung c without clip* | | | *34.27, 30.70* | | | | |

Note: `stack_comparison_2026-11-19.md` gives F's multi as 33.27, which matches 32.77 + 33.15 + 33.90 (seed 0
dev-selected, seeds 1–2 best test). Selecting by dev for all three seeds gives 32.39 (32.77, 31.64, 32.77); that is
the comparison used here.

### Single (1 vector)

| rung | best-dev-loss ckpt (all / low-sim / large) | final step 26.5k (all / low-sim / large) | multi RRF − single (best-dev-loss; all) |
|---|---|---|---|
| P3 | 21.28 | – | +1.7 |
| a | 25.80 / 11.30 / 10.71 | 25.99 / 10.73 / 10.12 | −2.3 |
| e (1 GPU, batch 100) | 25.42 / 11.30 / 10.71 | 25.42 / 11.30 / 10.71 | −1.1 |
| b | 33.52 / 20.90 / 20.83 | 34.27 / 23.73 / 24.40 | −3.0 |
| d | 32.96 / 21.47 / 21.43 | 34.09 / 25.42 / 26.19 | −1.9 |
| c (F driver: step 10k, dev-selected) | 35.97 / 25.42 / 25.60 | – | −4.9 |
| *F base single, seed 0 (step 10k)* | *35.22 / 25.42 / 25.00* | | *F multi − single: −2.5 (seed 0)* |
| *F identity io_proj single* | *35.97* | | |

Clipped updates on the single runs: a 0, e 0, b 2.1%, d 2.8%, c 3.0%. In rung b multi, the last clip came at update
31,550 of 53,000 (step ~15.8k).

### What each rung shows

- **P3 → a (identity init, LoRA).** Multi +0.6, single +4.5. Under LoRA, a random-init input/output pair barely hurts
  multi, but a random-init output projection costs the single model 4.5 points. This is where the sign flips.
- **a → e (clip).** Within noise on both sides (multi +0.75, single −0.4). LoRA gradient norms fall from about 1.6 to
  0.6, so a limit of 5 never binds.
- **e → b (full FT, lr 1e-5).** The large step. The 5 query vectors spread apart (cosine 0.85 → 0.65), and the hard
  subsets gain about 10. With random init (`P3_multi_sft`) the same change gives 21.28. The two changes interact; this
  ladder does not separate full FT from the lr change.
- **b → d (hard negatives).** +0.6 multi, −0.6 single. Within noise.
- **d → c (F's schedule and selection).** Multi unchanged on the full set (31.07); +1.2 to +1.7 on the hard subsets.
  Single gains +3.0 over d's best-dev-loss checkpoint, but only +1.9 over d's final step; most of the single's gain
  comes from avoiding dev-loss selection.
- **c vs F.** Rung c is F plus identity io_proj plus clip.
  - F with identity io_proj and no clip: 34.27 and 30.70 (two seeds). Rung c's 31.07 falls between them, so clipping
    has no visible effect.
  - Rung c vs F base: 31.07 vs a 32.39 dev-selected mean. The ~1-point difference is about one seed's spread.

## B. F recipe on AmbigQA (3 seeds)

1,800 steps (~45 epochs of 3,958 training questions), lr 1e-5, hard negatives 0.5, checkpoints every 300.
- Selection: best dev MRecall@100, separately for each merge method. Dev has 500 questions, so 0.2 points = 1 question.
- The train data (`clean_v3_hn/ambigqa`) has no question overlap with the 827-question test set.

| run | seed 0: step · dev · test · low-sim | seed 1 | seed 2 | mean test / low-sim |
|---|---|---|---|---|
| single | 1500 · 80.8 · 73.40 · 63.27 | 900 · 80.6 · 73.88 · 63.64 | 1500 · 80.6 · 73.64 · 63.64 | **73.64 / 63.52** |
| multi, RR | 1200 · 80.6 · 75.33 · 66.91 | 600 · 80.6 · 74.85 · 65.82 | 1500 · 80.8 · 74.12 · 63.27 | **74.77 / 65.33** |
| multi, RRF | 1500 · 80.4 · 73.88 · 64.73 | 1800 · 80.4 · 73.40 · 62.18 | 1200 · 80.0 · 73.88 · 64.36 | **73.72 / 63.76** |
| untrained INF-Retriever | dev 81.6 · test **77.39** · low-sim **67.64** | | | |

- **Multi − single.** RR: +1.9 / +1.0 / +0.5 overall (mean +1.1); low-sim +3.6 / +2.2 / −0.4 (mean +1.8). RRF: +0.1
  overall, +0.2 low-sim.
- **Training curve.** The test score changes little across checkpoints (range ≤ 1.6 within a run). Dev never reaches
  the base model's 81.6.
- **Query diversity.** The two query vectors start almost identical: cosine 0.92–0.93 at steps 300–600, falling to
  0.81 by step 1800. The trend is the same in all seeds.
- **References.**
  - Repro Llama-1B AMER multi: 64.09; repro singles: 60–66.
  - F's QAMPARI multi checkpoint, applied with no AmbigQA training: 64.21 RRF / 65.42 RR.
  - The old "untrained INF 72.55" (Oct-2 grid) was on the 21M-passage corpus. 77.39 is the number on the current index.

## Caveats

- **One seed per ladder rung.** F's two identity-io_proj seeds differ by 3.6 points, so single-rung differences under
  about 2 points are not resolved. The two large effects are 5–10 times that spread: e → b, and random vs identity init
  under full FT.
- **Full FT and the lr change move together in e → b.** Splitting them needs LoRA at lr 1e-5 or full FT at 5e-5.
- **Rung e single ran on 1 GPU with per-GPU batch 100.** The global batch and negative pool are the same as 2 × 50, as
  in session N's 1-GPU runs. It was killed twice on 2 GPUs by the cluster's low-utilization policy. Its dev loss is
  not comparable with the 2-GPU runs, because the eval batch is larger; its retrieval scores are comparable.
- **Checkpoints pruned after eval** (scores recorded above):
  - rungs a/b/d/e: step 26.5k deleted, so only the best-dev-loss checkpoints remain;
  - step-0 checkpoints of all runs;
  - non-selected AmbigQA checkpoints;
  - rung c: F's driver keeps its dev-selected and best-test steps.

## Files

- Per-run scores: `results/ladder/<run>/{dev,test}/scores.json`; query cosine: `qsim.json`.
- References: `results/ladder/base_inf_{qampari,ambigqa}`, `results/ladder/validate_{m,s}` (F base seed 0).
- Rung c driver log: `results/phaseC/phaseC.log` (`[ladder_c_*]`); its test vectors re-scored with the ladder
  scorer: `results/ladder/ladder_c_*`.
- Training logs: `sbatch_outputs/phaseC_ladder_*.out`, `phaseC_lambig_*.out`. Grad-norm lines: `[grad_norm]`.
- Queue log: `results/ladder/queue.out`. Code: `.claude/worktrees/ladder/training/inf_retriever/tools/ladder/`.
