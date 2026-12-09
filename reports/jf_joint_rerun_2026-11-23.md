# JF: joint document-encoder runs on F's recipe (interim, 2026-11-23)

Status (2026-12-09): waves 1, 2 and 3 done (wave 3 = seeds 1 and 2 of the joint pair; see "Seeds"). Nothing running. Earlier joint runs
(old recipe) are recorded in `reports/joint_doc_encoder_runs_2026-11-20.md`. Code: main `0249530` (`training/inf_retriever/tools/jf/`).

## Setup

All runs use F's S0 recipe, with gradient clipping added.
- **Data:** `data/training/clean_v3_hn_s0`.
- **Dev:** `data/phaseA/qampari_clean_v3_dev_s0.jsonl`, 2,459 questions. This is not the 500-question dev of the old joint runs, so dev scores are not comparable with theirs.
- **Test:** `data/amer_data/eval_data/qampari.jsonl`, 531 questions, the same test set as every F and old joint run.
- **Training:**
  - 10k steps, warmup 400, linear 0 → 1 sampling ramp, LR 1e-5, temperature 0.05, 2×H200 FSDP;
  - `--negative_hard_ratio 0.5`, `--force_causal`;
  - `--one_label_step`: a second update per step on the same questions, as in AMER's frozen-documents mode;
  - `--max_grad_norm 5.0`, which clips each of the two updates.
- **Joint vs frozen:** joint = trainable document encoder; frozen = `--freeze_doc_encoder`.
- **Selection:** the step with the lowest in-training dev loss (`eval_loss_sr1`, Hungarian loss at sampling rate 1).
  - Full-corpus evaluation covers the 2 lowest-loss steps, the final step, and step 5000 as a sanity check.
  - Every other checkpoint is deleted during training.
- **Metric:** MRecall@100. Multi-query runs use RRF over the k = 5 query embeddings.
- **Noise:** one paired standard error on test ≈ 2 points.

## Clipping check (all training logs pass `jf_clipcheck.py`)

| Run | Mean pre-clip norm | Max pre-clip norm | Optimizer steps clipped | Max post-clip norm |
|---|---|---|---|---|
| F single + clip | 2.08 | 15.1 | 2.9% | 5.0000 |
| F multi + clip | 2.03 | 31.0 | 2.2% | 5.0000 |
| Joint single + clip | 1.47 | 22.5 | 3.2% | 5.0000 |
| Joint multi + clip | 2.41 | 152.2 | 5.9% | 5.0000 |
| Joint multi + io_proj | 3.12 | 1886.0 | 11.0% | 5.0000 |
| Joint multi + hungarian_seq (at step 8650) | 2.81 | 97.5 | 13.2% | 5.0000 |
| Joint multi + docstop@5000 | 3.00 | 189.6 | 10.0% | 5.0000 |
| Joint multi + one_label_shuffled | 2.80 | 230.3 | 5.1% | 5.0000 |
| Joint single + clip, seed 1 | 1.48 | 23.0 | 3.4% | 5.0000 |
| Joint single + clip, seed 2 | 1.48 | 23.3 | 3.3% | 5.0000 |
| Joint multi + clip, seed 1 | 3.37 | 2710.2 | 10.6% | 5.0000 |
| Joint multi + clip, seed 2 | 3.12 | 358.0 | 11.8% | 5.0000 |

Every run makes 20,000 optimizer steps over 10,000 training steps: two clipped updates per step.

## Headline: test at the step with the lowest dev loss

Seed 0 only; the joint pair's 3-seed means are in "Seeds" below (joint single 44.07 ± 2.78, joint multi 29.76 ± 1.51).

| Run | Doc encoder | Step | Dev | Test | Reference (test) |
|---|---|---|---|---|---|
| F single + clip | frozen | 5000 | 46.24 | 34.84 | F single, no clip, same step: 35.03 |
| F multi + clip | frozen | 9000 | 49.08 | 32.77 | F multi, no clip, same step: 32.77 |
| **Joint single + clip** | trained | 1000 | 69.62 | **47.27** | old joint single (best): 53.30 |
| Joint multi + clip | trained | 7000 | 61.16 | 29.76 | old joint multi (best): 49.53 |

## Summary: selected step, best evaluated step, and the low-sim subset

Low-sim = the paper's hard third of QAMPARI test (177 questions whose golds lie farthest apart in INF space; `data/qampari/test531_lowsim_indices_paper.txt`). Rescored from saved lists with `tools/all_runs/rescore_lowsim.py`; CSV: `reports/jf_lowsim/rescore_jf_2026-11-30.csv`. "Best" is the best test among the 3–4 evaluated steps, so it is optimistic. One standard error ≈ 2 points on full test, ≈ 3.5 on low-sim. Seed 0 only.

| Run | Doc encoder | Query embs | Selected step (dev loss) | Test | Low-sim | Best evaluated step | Test | Low-sim |
|---|---|---|---|---|---|---|---|---|
| Untrained INF-Retriever | — | 1 | — | 24.48 | 9.60 | — | — | — |
| F single + clip | frozen | 1 | 5000 | 34.84 | 25.42 | 8000 | 35.40 | 25.42 |
| F multi + clip | frozen | 5 | 9000 | 32.77 | 25.42 | 5000 | 34.27 | 24.86 |
| **Joint single + clip** | trained | 1 | 1000 | **47.27** | **38.98** | 1000 | **47.27** | **38.98** |
| Joint multi + clip | trained | 5 | 7000 | 29.76 | 25.42 | 5000 | 38.42 | 32.77 |
| + hungarian_seq | trained | 5 | 4000 | 33.71 | 27.12 | 4000 | 33.71 | 27.12 |
| + io_proj | trained | 5 | 6000 | 31.26 | 29.38 | 6000 | 31.26 | 29.38 |
| + docstop@5000 (partial) | trained | 5 | 5000 | 38.42 | 32.77 | 5000 | 38.42 | 32.77 |
| + one_label_shuffled | trained | 5 | 7000 | 38.04 | 31.07 | 5000 | 41.81 | 32.77 |

- No multi-query run beats its single-query counterpart on low-sim, the subset where multiple query embeddings should help most: frozen 25.42 vs 25.42; joint at best 32.77 vs 38.98 (−6.2).
- one_label_shuffled's +3.4 on full test (step 5000) does not show on low-sim (32.77, same as joint multi).

## All scores we have (dev / test; "·" = not evaluated, checkpoint deleted)

| Run | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 7000 | 8000 | 9000 | 10000 |
|---|---|---|---|---|---|---|---|---|---|---|
| F single, no clip | 36.84 / · | 40.50 / · | 41.52 / · | 44.33 / · | 45.79 / 35.03 | 48.11 / · | 48.64 / · | 50.06 / · | 50.55 / 35.03 | 51.16 / 35.22 |
| F single + clip | · | · | · | · | 46.24 / 34.84 | · | · | 50.43 / 35.40 | · | 51.44 / 35.22 |
| F multi, no clip | 32.94 / · | 37.66 / · | 40.87 / · | 44.04 / · | 45.99 / · | 47.17 / · | 49.13 / · | 49.74 / 33.90 | 49.78 / 32.77 | 49.74 / 32.58 |
| F multi + clip | · | · | · | · | 45.63 / 34.27 | · | · | · | 49.08 / 32.77 | 49.33 / 31.64 |
| Joint single + clip | 69.62 / 47.27 | 72.06 / 45.39 | · | · | 72.22 / 43.50 | · | · | · | · | 72.18 / 42.37 |
| Joint multi + clip | · | · | · | · | 69.22 / 38.42 | · | 61.16 / 29.76 | 58.40 / 26.74 | · | 54.58 / 21.85 |
| Joint multi + hungarian_seq | · | · | · | 66.57 / 33.71 | 64.21 / 32.20 | · | · | · | · | 54.90 / 24.48 |
| Joint multi + io_proj | · | · | · | · | · | 62.63 / 31.26 | 59.58 / 27.50 | · | · | 55.96 / 22.22 |
| Joint multi + docstop@5000 (as run, see finding 9) | · | · | · | 67.95 / 35.97 | 69.17 / 38.42 | · | · | · | · | 63.85 / 32.02 |
| Joint multi + one_label_shuffled | · | · | · | · | 71.41 / **41.81** | · | 68.85 / 38.04 | 65.43 / 32.20 | · | 60.11 / 28.06 |

Why the remaining cells are empty:
- **Unclipped F runs:** F's queue scored dev at every step but test only at its selected steps. Only steps 10000 (single) and 8000/9000 (multi) are still on disk, and all of those already have test scores.
- **Clipped runs:** the JF driver keeps only the steps that get a full evaluation. Filling other steps would mean retraining.

## Dev-loss ranking (in-training eval, lower is better; lowest first)

| Run | Lowest loss → highest |
|---|---|
| F single + clip | 5000 0.632, 8000 0.633, 6000 0.636, 9000 0.636, 10000 0.637, …, 1000 0.682 (flat after 4000) |
| F multi + clip | 9000 2.164, 10000 2.165, 8000 2.183, 7000 2.212, …, 1000 2.621 (still falling) |
| Joint single + clip | 1000 0.043, 2000 0.048, 4000 0.058, 3000 0.059, …, 10000 0.083 (rises after ~1250) |
| Joint multi + clip | 7000 0.927, 8000 1.033, 6000 1.059, 5000 1.104, …, 10000 1.193 |
| Joint multi + io_proj | 6000 0.965, 7000 0.973, 5000 1.002, 8000 1.059, …, 10000 1.171 |
| Joint multi + docstop@5000 | 5000 1.104, 4000 1.141, 3000 1.207, 2000 1.356, 6000 1.570, …, 8000 1.606, 1000 1.704 (jumps 1.104 → 1.516 at step 5250) |
| Joint multi + one_label_shuffled | 7000 1.019, 8000 1.033, 6000 1.046, 5000 1.075, 9000 1.104, …, 10000 1.171, 1000 1.659 |
| Joint multi + hungarian_seq | 4000 1.216, 5000 1.220, 7000 1.249, 3000 1.259, …, 9000 1.412, 10000 1.542, 1000 1.585 |

## Each query embedding alone (test MRecall@100; embedding 1 … 5)

| Run, step | Emb 1 | Emb 2 | Emb 3 | Emb 4 | Emb 5 | RRF k=5 |
|---|---|---|---|---|---|---|
| F multi, no clip, 8000 | 35.59 | 13.56 | 21.28 | 15.25 | 19.77 | 33.90 |
| F multi, no clip, 9000 | 34.65 | 10.92 | 19.21 | 14.12 | 18.08 | 32.77 |
| F multi, no clip, 10000 | 34.46 | 9.60 | 17.14 | 13.56 | 15.82 | 32.58 |
| F multi + clip, 5000 | 34.27 | 22.41 | 24.86 | 25.24 | 25.99 | 34.27 |
| F multi + clip, 9000 | 33.52 | 10.92 | 15.82 | 17.14 | 17.70 | 32.77 |
| F multi + clip, 10000 | 33.71 | 8.66 | 14.31 | 14.69 | 14.88 | 31.64 |
| Joint multi + clip, 5000 | 39.17 | 11.30 | 10.73 | 6.21 | 6.21 | 38.42 |
| Joint multi + clip, 7000 | 28.63 | 0.38 | 0.56 | 1.13 | 0.94 | 29.76 |
| Joint multi + clip, 8000 | 30.51 | 0.56 | 0.75 | 0.75 | 0.00 | 26.74 |
| Joint multi + clip, 10000 | 28.25 | 0.19 | 0.75 | 0.56 | 0.00 | 21.85 |
| Joint multi + hungarian_seq, 4000 | 38.98 | 0.75 | 0.00 | 0.94 | 3.77 | 33.71 |
| Joint multi + hungarian_seq, 5000 | 36.16 | 1.13 | 0.00 | 0.75 | 1.51 | 32.20 |
| Joint multi + hungarian_seq, 10000 | 23.35 | 1.32 | 0.00 | 0.19 | 0.19 | 24.48 |
| Joint multi + io_proj, 6000 | 33.15 | 0.56 | 2.07 | 0.38 | 1.69 | 31.26 |
| Joint multi + io_proj, 7000 | 30.13 | 0.00 | 0.19 | 0.00 | 0.38 | 27.50 |
| Joint multi + io_proj, 10000 | 27.12 | 0.00 | 0.38 | 0.00 | 0.19 | 22.22 |
| Joint multi + docstop@5000, 4000 | 38.79 | 5.46 | 9.04 | 5.27 | 2.82 | 35.97 |
| Joint multi + docstop@5000, 5000 | 39.17 | 11.30 | 10.73 | 6.21 | 6.21 | 38.42 |
| Joint multi + docstop@5000, 10000 | 29.19 | 8.47 | 11.86 | 14.50 | 18.27 | 32.02 |
| Joint multi + one_label_shuffled, 5000 | 43.31 | 13.37 | 5.46 | 4.52 | 3.77 | 41.81 |
| Joint multi + one_label_shuffled, 7000 | 38.98 | 6.21 | 3.20 | 3.77 | 3.58 | 38.04 |
| Joint multi + one_label_shuffled, 8000 | 38.98 | 0.75 | 0.00 | 0.38 | 1.13 | 32.20 |
| Joint multi + one_label_shuffled, 10000 | 35.03 | 0.38 | 0.00 | 0.00 | 0.19 | 28.06 |

For joint multi at step 5000, RRF with k = 1…5 gives 39.17, 37.85, 39.55, 39.17, 38.42 on test. Adding embeddings never helps.

## Seeds (joint pair, seeds 0 / 1 / 2)

Test MRecall@100 (low-sim in brackets). Mean ± sample standard deviation over the 3 seeds. CSV: `reports/jf_lowsim/rescore_jf_seeds_2026-12-09.csv`.

| Run | Step | Seed 0 | Seed 1 | Seed 2 | Mean ± sd (test) | Mean (low-sim) |
|---|---|---|---|---|---|---|
| Joint single | selected (1000 / 1000 / 3000) | 47.27 (38.98) | 42.37 (35.03) | 42.56 (34.46) | **44.07 ± 2.78** | **36.16** |
| Joint single | 5000 | 43.50 (32.77) | 42.00 (36.72) | 44.44 (35.59) | 43.31 ± 1.23 | 35.03 |
| Joint single | 10000 | 42.37 (32.77) | 43.13 (36.16) | 43.13 (35.59) | 42.88 | 34.84 |
| Joint multi | selected (7000 in all seeds) | 29.76 (25.42) | 31.26 (29.94) | 28.25 (23.73) | 29.76 ± 1.51 | 26.36 |
| Joint multi | 5000 | 38.42 (32.77) | 39.74 (32.20) | 35.59 (32.20) | 37.92 ± 2.12 | 32.39 |
| Joint multi | 6000 | · | 37.66 (32.20) | 35.03 (30.51) | — | — |
| Joint multi | 10000 | 21.85 (22.03) | 24.67 (25.99) | 21.47 (19.77) | 22.66 | 22.60 |

Other evaluated steps: joint single seed 1 step 2000 41.62 (29.94); seed 2 step 2000 46.14 (37.85).

Joint multi, each query embedding alone (test; embedding 1 … 5):

| Step | Seed 1 | Seed 2 |
|---|---|---|
| 5000 | 38.61 / 14.31 / 8.85 / 6.78 / 5.65 | 37.66 / 14.12 / 7.53 / 3.20 / 6.78 |
| 6000 | 36.91 / 14.12 / 8.85 / 8.85 / 5.46 | 35.78 / 8.29 / 4.33 / 2.26 / 5.65 |
| 7000 | 29.38 / 0.19 / 1.13 / 0.38 / 0.00 | 28.81 / 0.19 / 0.19 / 0.38 / 1.13 |
| 10000 | 29.94 / 0.38 / 0.56 / 0.00 / 0.19 | 28.06 / 0.00 / 0.19 / 0.00 / 0.19 |

- **Seed 0's joint single (47.27) was a lucky seed.** Seeds 1 and 2 give 42.4 and 42.6 at their selected steps. Mean 44.07, still +9.2 over frozen F single (34.84, seed 0).
- **The joint multi collapse reproduces in every seed, between steps 6000 and 7000.** Embeddings 2–5 go from 2–14 to 0–1 and embedding 1 drops by about 7 points, and dev loss picks step 7000 each time.
- **Single beats multi in every seed and on both test sets.** At the selected steps: −14.3 test, −9.8 low-sim. At step 5000 (before the collapse): −5.4 test (every seed), −2.6 low-sim (0, −4.5, −3.4 per seed).

## Findings so far

1. **Clipping changes nothing for the frozen runs.** Every clipped frozen score is within 1 point of the unclipped F run at the same step. The multi−single test gap stays at about 2 points.
2. **A trainable document encoder helps on test.**
   - Single: 47.27 vs 34.84 (+12.4) at each run's selected step.
   - Step 5000: +8.7 for single and +4.2 for multi.
3. **Joint single is best early and declines afterwards.** Test falls from 47.27 at step 1000 to 42.37 at step 10000, while dev stays flat at about 72.
   - Dev loss tracks this decline; dev recall does not.
   - Joint single is still 6 points below the old joint single (53.30). That run used bidirectional attention, no clipping, a shorter schedule and a different split.
4. **The extra multi-query embeddings are weak, and weaker with a joint document encoder.**
   - In every multi run, embedding 1 alone matches or beats RRF over all five.
   - Frozen: embeddings 2–5 score 22–26 at step 5000 and fall to 9–18 by step 9000–10000.
   - Joint multi: embeddings 2–5 are already at 6–11 by step 5000.
   - So the multi-query model behaves like a single-query model and trails joint single by 5 points at step 5000.
5. **Joint dev scores are about 25 points above test (frozen: about 11–17).** The trainable document encoder helps dev questions, which come from the training distribution, far more than the test set. Dev is a poor guide for joint runs; dev loss is a better one.

6. **Joint multi collapses between steps 5000 and 7000, but dev loss keeps improving.**
   - Test falls from 38.42 to 29.76 and dev from 69.22 to 61.16, and keeps falling to 21.85 / 54.58 at step 10000.
   - Embeddings 2–5 drop to about 1% on test, and embedding 1 falls from 39.17 to 28.63.
   - Dev loss falls over the same steps, from 1.104 to 0.927.
   - The likely reason is that dev loss is scored only against each batch's own candidate passages (golds and sampled negatives), so it cannot see the full corpus degrading as the document encoder changes. This is the late collapse of the old joint runs.
   - Consequence: the dev-loss rule picks a collapsed checkpoint for joint multi.

7. **`+hungarian_seq` does not rescue the extra embeddings (interim, step 4000 only).** Its dev loss bottoms out earlier (step 4000) and its selected checkpoint scores 33.71 on test, below joint multi at step 5000 (38.42). Embedding 1 alone gives 38.98; embeddings 2–5 already score 0–4, so RRF over them hurts by about 5 points.
8. **`+io_proj` does not help either (interim, step 6000).** Test 31.26, below joint multi at step 5000 (38.42) and close to plain joint multi at its collapsed step 7000 (29.76). The extra embeddings have already collapsed (0–2 on test). Step 10000 falls further, to 22.22 (embedding 1 alone 27.12), the same late decline as plain joint multi (21.85).
9. **`+docstop@5000` is recorded as run, but it is not a document-encoder freeze** (user decision 2026-11-28: keep as is, no rerun yet).
   - `--doc_grad_until 5000` only encodes documents under `no_grad` after step 5000 (`src/inbatch.py:1005-1011`). Queries and documents share one encoder, so the query-side updates keep moving the document embeddings, now with nothing keeping them aligned.
   - The one-label update (`finetuning_multi_paper.py`, `_install_one_label_step`) calls `model(**extra, ...)` without `doc_grad`, so it defaults to `True`. After step 5000, half of the optimizer updates still backpropagate through the documents.
   - Dev loss jumps at once, from 1.104 at step 5000 to 1.516 at step 5250, and stays at 1.57–1.61 to step 10000.
   - Steps 4000 and 5000 come before the switch, so they replicate joint multi (seed 0; joint multi scored 38.42 at step 5000). Step 10000 measures this partial version. A true freeze would copy the encoder into a separate frozen document encoder at step 5000 (the frozen F classes already have `self.doc_encoder`) and pass `doc_grad` to the one-label update.
   - Results: step 5000 reproduces joint multi exactly on test (38.42; dev 69.17 vs 69.22), so evaluation is deterministic. Step 4000: 35.97.
   - Step 10000: 32.02, against 21.85 for plain joint multi. Even this partial stop slows the late collapse, and embeddings 2–5 stay alive (8–18 on test, vs 0–1). Embedding 1 still drops (39.17 → 29.19), so it does not beat step 5000.
10. **`+one_label_shuffled` gives the best joint multi score so far, at step 5000: 41.81 test** (embedding 1 alone 43.31), +3.4 over joint multi at the same step (≈ 1.7 standard errors, one seed).
   - The dev-loss rule picks step 7000 (38.04), and it still collapses later: 32.20 at 8000, 28.06 at 10000, with embeddings 2–5 at 0–1.
   - Still below joint single (47.27), and the extra embeddings still do not help: embedding 1 alone beats RRF at every step.

## Pending

- **Wave 2** (each adds one change to joint multi):
  - `+io_proj`: **done**. Step 6000 selected (test 31.26); step 7000 27.50; step 10000 22.22. Step 5000 was pruned before the selection change.
  - `+hungarian_seq`: **done**. Step 4000 selected (test 33.71); step 5000 32.20; step 10000 24.48. Only step 4000 is kept.
  - `+docstop@5000` (partial; see finding 9): **done**. Step 5000 selected (test 38.42); 4000 35.97; 10000 32.02.
  - `+one_label_shuffled`: **done**. Step 7000 selected (test 38.04); 5000 41.81; 8000 32.20; 10000 28.06.
- **Wave 3** (seeds 1 and 2 of joint multi and joint single): **done** 2026-12-04 (see "Seeds"). Seeds confirmed in the logs; `jf_clipcheck` PASS. A login-node reboot on 2026-12-02 killed the drivers; they were resumed on a-0 by `tools/jf/jf_resume_wave3.sh` with no lost results.
- A true document-encoder freeze (finding 9) is not queued; the user will decide later. Wave 4 (bidirectional) is optional.
