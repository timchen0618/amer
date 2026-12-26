# AmbigQA final runs: three frozen encoders × multi/single, plus joint INF (2026-12-13)

Plan approved 2026-12-09:
- **Sweep:** for each frozen doc encoder (INF-Retriever, Nemotron, Qwen3-Embedding) × {multi, single}, run seed 0 over
  lr {5e-6, 1e-5, 2e-5, 5e-5} × epochs {60, 120} (48 runs).
- **Selection, dev only:**
  - within a run, keep the lowest-dev-loss checkpoint;
  - across runs, the best dev MRecall@100 wins (multi uses RRF fusion of its k = 2 lists);
  - ties go to RR fusion, then to the lower dev loss. Test is never used.
- **Winners:** seeds 1 and 2.
- **Joint INF:** the trained-doc-encoder version at the frozen-INF winner's setting, 3 seeds. It reports two checkpoints:
  - lowest dev loss ("bdl");
  - the half-way step ("mid").

Data: dev has 500 questions (0.2 points = 1 question) and test has 827. Low-sim is the hard test subset stored in each
`scores.json` (`mrecall@100_lowsim`). Nemotron and Qwen3 train with their own mined hard negatives.

## Headline

1. **Every trained AmbigQA model is below its untrained encoder on test.**
   - Frozen-doc-encoder models: 2.8–5.9 points below.
   - Joint INF single: the closest, at 75.25 vs 77.39.
   - This is the same pattern as the 11-22 ladder report.
2. **Multi does not beat single for any encoder.**
   - On test: −1.25 (INF), −0.97 (Nemotron), −2.46 (Qwen3).
   - With RR fusion the gap narrows to −0.3 to −0.7 for INF and Nemotron.
   - On low-sim, multi is 1.9–2.4 points below single for INF and Nemotron.
3. **Training the doc encoder (joint) helps single and hurts multi.**
   - Single: +0.7 over frozen single (75.25 vs 74.57).
   - Multi: −3.7 vs frozen multi (69.61 vs 73.32).
   - **Training longer collapses joint multi.** At half the run (step 2280) it drops to 54.37 ± 2.69 test. Joint single
     also falls at half the run (67.03), but less.
4. **One selection had to be redone.** The first Qwen3 single winner (lr 5e-5, 60 epochs) kept its step-0 checkpoint, i.e.
   the untrained model. Runs like that are now excluded (user decision, option B, 2026-12-13), and Qwen3 single was
   re-selected as lr 5e-6 × 60 epochs, 3 seeds. Section 4 has the details.

## 1. Selected settings, 3 seeds (test MRecall@100, mean ± sd)

| encoder | mode | setting (layout) | dev | test | low-sim | untrained test / low-sim |
|---|---|---|---|---|---|---|
| INF-Retriever | multi RRF | lr 1e-5, 120 ep (1 GPU × 100) | 79.07 ± 0.50 | 73.32 ± 0.73 | 62.54 ± 0.96 | 77.39 / 67.64 |
| | multi RR | | 80.27 ± 0.42 | 73.88 ± 0.73 | 63.39 ± 1.11 | |
| | single | lr 1e-5, 120 ep (1 GPU) | 79.53 ± 0.90 | **74.57 ± 0.31** | **64.48 ± 0.21** | |
| Nemotron | multi RRF | lr 2e-5, 60 ep (2 GPUs × 50) | 77.93 ± 0.64 | 72.63 ± 0.60 | 64.24 ± 0.42 | 77.99 / 69.82 |
| | multi RR | | 78.60 ± 0.40 | 73.32 ± 0.37 | 64.73 ± 0.96 | |
| | single | lr 2e-5, 60 ep (1 GPU) | 79.13 ± 0.50 | **73.60 ± 0.78** | **66.67 ± 1.87** | |
| Qwen3-Embedding | multi RRF | lr 1e-5, 60 ep (2 GPUs × 50) | 72.27 ± 1.15 | 66.39 ± 0.79 | 59.03 ± 1.17 | 72.31 / 61.82 |
| | multi RR | | 73.07 ± 1.33 | 67.76 ± 0.14 | 59.27 ± 0.37 | |
| | single | lr 5e-6, 60 ep (1 GPU) | 76.73 ± 0.46 | **68.84 ± 0.46** | 58.91 ± 1.31 | |
| | *single, excluded step-0 winner (reference)* | *lr 5e-5, 60 ep* | *75.73 ± 2.19* | *68.60 ± 3.47* | *58.55 ± 3.69* | |
| *A2a reference (`lambig_*`, F recipe)* | *multi RRF / RR* | *lr 1e-5, 1800 steps, dev-MRecall step selection* | – | *73.72 / 74.77* | *63.76 / 65.33* | |
| | *single* | | – | *73.64* | *63.52* | |

The `lambig_*` row comes from `reports/ladder_ambigqa_2026-11-22.md` §B. It used a different checkpoint rule: the best
dev MRecall over steps 300–1800. Even so, it lands within about 1 point of the new INF rows.

Per-seed values (best-dev-loss step · dev · test · low-sim) are in the table that `ambig_final.py` prints.
- **INF multi:** step 492 in all 3 seeds.
- **INF single:** steps 312 / 234 / 312.
- **Nemotron multi:** steps 380 / 304 / 304.
- **Nemotron single:** steps 312 / 390 / 312.
- **Qwen3 multi:** steps 798 / 722 / 722.
- **Qwen3 single:** steps 117 / 160 / 320 (the excluded lr 5e-5 run: **0** / 39 / 39).

All of these fall within the first 7–35% of training. For example, INF multi is at epoch 12 of 120.

### Differences (means over seeds)

| encoder | multi − single test (RRF / RR) | multi − single low-sim | multi − untrained test | single − untrained test |
|---|---|---|---|---|
| INF | −1.25 / −0.68 | −1.94 / −1.09 | −4.07 / −3.51 | −2.82 |
| Nemotron | −0.97 / −0.29 | −2.42 / −1.94 | −5.36 / −4.67 | −4.39 |
| Qwen3 | −2.46 / −1.09 | +0.12 / +0.36 | −5.92 / −4.55 | −3.47 |

## 2. Joint (trained) INF doc encoder, 3 seeds

The setting matches the frozen-INF winner per mode: lr 1e-5, 120 epochs. The layout does not match: joint runs train on
2 GPUs × 50, i.e. 38 (multi) or 39 (single) steps per epoch.

| mode | checkpoint | step | dev | test | low-sim |
|---|---|---|---|---|---|
| multi RRF | lowest dev loss | 608 (all seeds) | 74.53 ± 0.46 | 69.61 ± 1.65 | 60.48 ± 2.37 |
| multi RR | lowest dev loss | | 75.33 ± 1.36 | 70.54 ± 2.14 | 61.09 ± 2.18 |
| multi RRF | half run | 2280 | 63.00 ± 1.64 | 54.37 ± 2.69 | 47.27 ± 1.93 |
| multi RR | half run | 2280 | 63.13 ± 2.84 | 54.70 ± 3.18 | 47.40 ± 3.30 |
| single | lowest dev loss | 156 / 234 / 156 | **81.27 ± 0.95** | **75.25 ± 0.99** | **66.91 ± 2.21** |
| single | half run | 2340 | 75.67 ± 1.97 | 67.03 ± 3.88 | 56.73 ± 4.77 |

- **Joint single is the best trained model in this study** on dev and test. Even so, it is 2.1 test points below
  untrained INF and does not reach it on low-sim.
- **Joint multi is worse than frozen multi from its best checkpoint onwards.** It then degrades about 15 points by
  half the run.
  - The seeds also diverge: the half-run test range is 51.3–56.4.
  - A trainable doc encoder with k = 2 query vectors drifts away from the corpus geometry that the frozen INF provides.

## 3. Seed-0 sweep (selection table, dev only; test shown for the record)

`results/ladder/ambig/selection.tsv` is written by `tools/ladder/ambig_select.py`.

Notes on the sweep:
- **No learning rate wins consistently.** Each group picks a different lr, and the dev spread within a group is
  about 1–4 points.
- **INF:** the 120-epoch runs won both modes, by 0.6–1.0 dev.
- **Nemotron and Qwen3:** the 60-epoch runs won.
- **Dev ranking vs test ranking:** for INF the dev winner is also within 0.3 of the best test. For Nemotron single,
  the dev winner (73.0 test) is 0.8 below the best test (73.8, at 120 epochs).

## 4. Caveats

1. **The Qwen3 single selection is degenerate.**
   - What happened:
     - Every run saves a lowest-dev-loss candidate at the step-0 eval.
     - At lr 5e-5, the dev loss never went below its step-0 value (0.516), so the run kept the untrained model.
     - Its scores match untrained Qwen3: dev 78.2 vs 78.6, test 72.43 vs 72.31.
     - That beat every trained Qwen3 single run on dev (best 77.0), so it was selected.
   - Seeds 1 and 2 at the same setting went below their step-0 loss after 1 epoch. They kept step 39, scoring 65.66 and
     67.71 on test.
   - The as-selected row therefore mixes an untrained checkpoint with two trained ones.
   - No other run in the 48-run sweep kept step 0.
   - **Fix (user decision, option B, 2026-12-13):**
     - `ambig_select.py` now excludes runs whose best-dev-loss step is 0;
     - Qwen3 single re-selected as lr 5e-6, 60 epochs (dev 77.0, tied with 120 epochs and broken by the lower dev loss);
     - its seeds 1 and 2 trained on 12-13 with the 1-GPU loader that keeps incomplete batches (40 batches per epoch,
       vs 39 for seed 0), so this row mixes loaders;
     - the excluded run's 3 seeds stay in the table as a reference row.
2. **Option B mixes GPU layouts (decision of 2026-12-11).**
   - The 2-GPU 120-epoch multis were cancelled by Torch's low-GPU-utilization policy at about 2–2.5 h. So:
     - 120-epoch multis ran on 1 GPU × 100 with incomplete batches kept: 41 steps per epoch, every question every epoch,
       one gold count per step;
     - 60-epoch multis ran on 2 GPUs × 50 with `drop_last`: 38 steps per epoch, two independent 50-question batches per
       step.
   - The INF multi winner is a 1-GPU run; Nemotron and Qwen3 multi winners are 2-GPU runs. Part of INF's 120-epoch lead
     (+1.0 dev over the best 60-epoch run) could be the layout.
   - The other encoders' 120-epoch 1-GPU runs did not win, so the layout is not a systematic advantage.
   - Dev loss is only compared within a run. The values differ by layout: about 1.59 on 1 GPU vs 1.35 on 2 GPUs,
     because of the eval batch of 100 vs 50.
3. **`drop_last` changed during the study.**
   - Singles launched before 2026-12-11 used `drop_last` on 1 GPU (39 steps per epoch). This covers all singles in the
     sweep and seeds 1, 2 of the single winners.
   - Runs launched from 12-11 on keep incomplete batches on 1 GPU (`finetuning_multi.train_drop_last`, see CLAUDE.md).
   - The multi seeds launched after 12-11 match their seed 0's layout.
4. **Joint vs frozen layout.**
   - Joint runs used 2 GPUs × 50. The frozen INF winners they are paired with ran on 1 GPU.
   - Joint and frozen multi also differ in steps per epoch (38 vs 41).
5. **Selection uses dev only.** Test numbers in the selection table were never used to choose.

## 5. Files

- Drivers, all in `.claude/worktrees/ladder/training/inf_retriever/tools/ladder/` (ladder branch):
  - `ambig_lib.sh`
  - `ambig_queue.sh` (runs the queue from `results/ladder/ambig/items.txt`)
  - `ambig_stage2.sh`
  - `ambig_select.py`
  - `ambig_joint.sh`
  - `ambig_final.py` (the tables above)
  - `ambig_verify_1gpu.sh`
- Scores: `results/ladder/<run>/{dev,test}/scores.json`. Run names:
  - `agrid_<enc>_<mode>_lr<lr>_ep<ep>[_s1|_s2]` for the frozen runs;
  - `ajoint_<mode>_lr1e-5_ep120_s<k>__{bdl,mid}` for the joint runs.
- Logs:
  - `sbatch_outputs/phaseC_<run>.out`
  - `results/ladder/ambig/queue.log`
  - `results/ladder/ambig/disk.log`
- Checkpoints kept: `checkpoints/ambigqa/`
  - winners and their seeds (best_dev_loss);
  - joint runs (best_dev_loss and step-2280/2340).
  - Losing sweep checkpoints were deleted; their scores remain.
- Deletable (not used): `checkpoints/ambigqa/agrid_inf_multi_*_ep120.dead_*` (5 runs killed by the low-utilization
  policy) and `checkpoints/ambigqa/averify_*` (5 drop_last verification runs), about 115 GB.
