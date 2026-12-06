# Catalog B: session F, frozen document encoder, INF-Retriever-v1-1.5B query model, QAMPARI (category 2a_inf)

`catalog_B.csv` has 80 rows, one per (run, seed), all `status = done`:
- 22 `C_*` runs (objective audit, 2026-10-13 to 10-23): data `clean_v3_hn`, all multi.
- 58 `S0_*` runs (2026-10-28 to 11-22): 44 multi, 14 single.

No F frozen run is running or queued (`squeue`, 2026-11-22). The joint `clean_v3_jf_*` jobs in the queue belong to another catalog.

Every run uses:
- the frozen INF-Retriever-v1-1.5B document encoder (shared corpus embedding `wikipedia_embeddings/qampari/shared_frozen_base_512`);
- the INF-1.5B query model with full fine-tuning (no LoRA);
- AdamW with a linear LR schedule, batch 50 per GPU (per `opt.txt`).

The `S0` rows were checked against each checkpoint's `opt.txt`. The `C_*` checkpoint dirs are gone, so their settings come from the driver's `submitted training job ... extra='...'` line.

## Data tags
- `clean_v3_hn`: `data/training/clean_v3_hn/qampari/train_data.jsonl`, with mined hard negatives. Dev = clean dev500 (500 questions). Dev scores of these runs are therefore not comparable with `S0` dev scores.
- `S0`: seeded 90/10 split of the clean_v3_hn train+dev pool (`tools/build_seed_split.py --seed 0`), keeping only questions with 5–8 unique golds.
  - Train: `data/training/clean_v3_hn_s0/qampari/train_data.jsonl`, 22,134 questions.
  - Dev: `data/phaseA/qampari_clean_v3_dev_s0.jsonl`, 2,459 questions. It is used both for in-training eval and for checkpoint selection.
  - No overlap with test.
- Test is always QAMPARI test (531 questions, `data/amer_data/eval_data/qampari.jsonl`), retrieved over the full 25.86M-passage corpus.

## Columns as filled here
- `test_all`: MRecall@100 on test at `sel_step`, taken from the driver's `RESULT` line.
  - Multi: RRF (c = 60) fusion of the k = 5 per-step top-100 lists.
  - Single: plain MRecall@100.
- `dev`: the same metric on full dev (dev500 or S0 dev, see above).
- `test_large3`: F's large-distance third of test (168 questions), from F's `fusion_eval.py` outputs (`results/phaseC/fusion_S0_*test.json`, `results/phaseC/fusion/{frozen,extra_besttest,stageA,last_ckpt,combo_*,rseed_batch*,single_rseed*}.json`). For multi rows it is the `rrf_c60` entry. Rows with no fusion entry took it from `reports/all_runs/rescore_qampari.csv`:
  - the old `_seedN` runs;
  - `_ioproj_seed1`;
  - the `_clip` runs;
  - the `*_seq_ioproj` / `*_sequsedioproj` rows that are missing from the fusion files.

  For S0 rows the rescore and fusion values agree wherever both exist.
- `test_lowsim`: the paper's low-similarity subset (177 questions), from `reports/all_runs/rescore_qampari.csv` (central rescore). Filled for S0 rows only; left empty for every `C_*` row (see data issues).
- `query_cos`: `query_pair_cos` (mean pairwise cosine of the 5 query vectors, test) from `<score_dir>/test_geom.json`. It matches `results/phaseC/geometry_seed_summary_sel.json` for the headline runs.
- `score_dir`: `results/phaseC/full/qampari/clean_v3_f_qampari_<run>_s<sel_step>`. All 80 exist.
  - S0 multi dirs have `test_steps.jsonl` (per-step lists), `test_qemb.npy` and `test/qampari.jsonl`.
  - S0 single dirs have `test/qampari.jsonl`.
  - `C_*` dirs have only `test/qampari.jsonl` (see data issues).
- `single_counterpart`: see the matching rules below. The reason for each choice and any mismatch is in `notes`.
- `notes`: every other test-evaluated step of the run, as dev / test / large third, with tags for the final step, the lowest-dev-loss step and the best-test step. This covers the "final-step test score" for rows whose selected step is not the final one.
- `target_doc_cos` is empty: it applies to joint runs only.

## Selection rules (`sel_rule`)
- `DR`: the step with the best full-dev MRecall@100 (RRF k = 5 for multi), with ties going to the earliest step. This is `f_run.sh`'s "dev-selected" step.
  - `C_*`: every 250 steps on dev500.
  - `S0`: every 1000 steps plus step 2500 on S0 dev.
  - Test was run on the top 2 steps by dev, the final step and, for S0, the step with the lowest `eval_loss_sr1` (Hungarian dev loss at sampling rate 1.0).
- `DL`: lowest in-training dev loss. Used only by the two `_clip` runs, which session JF launched with `tools/jf/jf_run.sh`. Those runs evaluate only 3 steps with retrieval.

## Schedule terms (multi only; `-` for single)
At each generation step t > 0 during training, the model's next input is either a gold document embedding (teacher forcing) or its own previous output (self-feeding). The **sampling rate** is the probability of self-feeding. `t` is the training step and `T` the total number of steps.
- `linear` ("no-cap" in F's reports): rate = min(1, t / (f·T)).
  - Default f = 1: a linear ramp from 0 to 1 over the whole run.
  - Extras `sat50` / `sat75` = f 0.5 / 0.75: the ramp reaches 1.0 at 50% / 75% of training and stays there.
- `cap`: the paper / legacy schedule, rate = min(10·t/T, 0.8) (`--sampling_saturate_frac 0.1 --sampling_cap 0.8`). The rate reaches 0.8 after 10% of training, so 20% of later inputs are always teacher-forced.
- `const`: rate 1.0 from step 0 (`--full_sampling`, the paper's "multi_sampling"). The model always feeds its own outputs and never sees a gold. This is the same thing as `full-samp` in other catalogs.
- `mult10`: min(10·t/T, 1). The paper's multiplier of 10 without the 0.8 cap, so training is fully self-fed after 10% of the steps.

## Extras glossary
- `onelabel`: `--one_label_step`. After every optimizer step, a second forward / backward / optimizer step on a one-gold version of the same batch. Each question keeps one random gold and one negative, so k = 1 and output 0 is trained alone (the legacy `--mix_one_label_shuffled` step, but with the batch's own questions). The LR scheduler steps once per training step.
  - In single runs the same flag is called **`2step`** in the run name (`S0_single_10k_2step*`). There it is a second update per step on an independent redraw of the same questions' gold and negatives, which gives the step-matched update budget.
  - I tag both modes `onelabel` so that counterparts match.
- `causal`: `--force_causal`. The INF query encoder runs with a causal attention mask. The default (no tag) is the model's native bidirectional attention. The frozen document encoder is unaffected.
- Input/output layers (identity-initialized unless noted):
  - `ioproj`: `--io_proj`, both layers (`src/inbatch_proj.py`).
    - Output layer: a linear map on the query state, identity init. Documents are not projected.
    - Input layer: a linear map on the L2-normalized fed vector, init 0.655·I (the mean token-embedding norm).
  - `inproj`: input layer only (`--io_proj_mode in`; run names `C_multi_inproj`, `*_ioproj_in`).
  - `outproj`: output layer only (`--io_proj_mode out`). Single runs only support this mode, because a single run has no fed input; there it is named `ioproj_out` in the run name.
  - `mlpin`: a 2-layer MLP on the fed vector, no output layer (`--io_proj_mode mlp_in`; run names `*_ioproj_mlpin`).
  - `ioprojrand`: both layers with nn.Linear's default random init (`--io_proj_init random`), as in the paper's legacy `src/model.py`.
- Losses (multi only). The default is plain Hungarian: one global assignment of the k outputs to the golds, with the question's other golds as negatives.
  - `seq`: `--loss_fn hungarian_seq`. Output t may not be matched to a gold that was already fed in before it, which blocks the copy shortcut.
  - `seqused`: `--loss_fn hungarian_seq_used`. Same matching rule, but only golds already used before t count as same-question negatives; later golds are masked.
  - `masked`: `--loss_fn hungarian_masked`. The question's other golds are masked out of the denominator.
  - `hps<w>`: `--loss_fn hungarian_plus_single --single_loss_weight w`. Hungarian plus w times a single-query loss on output 0. `C_hps025_seq_ioproj` uses `hungarian_seq` as its multi term.
- `detach`: `--detach_fed_output`. The model's own fed-back output is detached, so later steps send no gradient into earlier ones.
- `fednorm`: `--fed_norm token`. Every fed vector is rescaled to the mean token-embedding norm.
- `noHN`: `--negative_hard_ratio 0.0`. Random negatives only; the default is 0.5 mined hard negatives.
- `neg3` / `neg15`: `--negative_ctxs` 3 per gold (multi) or 15 per question (single). The default is 1.
- `clip5`: `--max_grad_norm 5.0` (gradient clipping, also applied to the one-label update).
- Temperature (`temp` column): the InfoNCE temperature. 0.05 unless the run name has `t01` (0.1), `t001` (0.01), `t002` (0.02) or `t003` (0.03).
- `lr2e5`: lr 2e-5. The driver's header line prints `lr=1e-5`, but the extra `--lr 2e-5` overrides it; `opt.txt` confirms 2e-05.

## seed vs rseed
- No suffix: seed 0.
- `_rseedN` (2026-11-15 onward): the proper reruns with `--seed N`. The seed now also drives the multi batch sampler, `Random(seed*1000003 + epoch)`; seed 0 gives the old order. These are the seeds 1/2 in `results/phaseC/seed_report.md`.
- `_seedN` (2026-11-14): the first seed reruns, which had a flaw. `GoldLengthGroupedBatchSampler` ordered batches with `Random(seed + epoch)`, so seed s at epoch k reused seed 0's grouping from epoch k+s. Over ~46 epochs the seeds share ~44 epochs of batch groupings, shifted; gold shuffles, negatives and dropout did differ.
  - F calls these "partial seeds" and keeps them only as a record.
  - The rows are included (seed 1 or 2), with a note.
  - Prefer `_rseedN` for seed statistics.
- Single mode uses a torch-seeded `RandomSampler` and was never affected. That is why no single `_seedN` runs exist and the single `_rseedN` runs serve as counterparts for both.

## Single-counterpart matching
- Settings that count as multi-only, and so are not matched: schedule, k, aggregation, Hungarian-loss variants (seq / seqused / masked / hps), the input-side layers (inproj / mlpin, and the input half of ioproj), detach and fednorm.
- Exact matches:
  - `S0_multi` / `S0_cap` / `S0_const` ↔ `S0_single` (2500 steps)
  - `S0_10k` / `S0_cap_10k` / `S0_const_10k` / `S0_mult10_10k` ↔ `S0_single_10k`
  - `S0_cap10k_onelabel` ↔ `S0_single_10k_2step`
  - `S0_cap10k_onelabel_nohn` ↔ `S0_single_10k_2step_nohn`
  - every `*_onelabel_causal` multi (cap or linear, with seq / seqused / inproj / mlpin) ↔ `S0_single_10k_2step_causal`
  - `_rseedN` ↔ `S0_single_10k_2step_causal_rseedN`
  - `t00x` ↔ single `t00x`
  - `lr2e5` ↔ single `lr2e5`
  - `_clip` ↔ single `_clip`
- `ioproj` multi ↔ `S0_single_10k_2step_causal_ioproj_out`: the identity-init output layer, the only part that applies to a single run. This also covers `seq_ioproj` and `sequsedioproj`.
- Closest, not exact (the difference is in each row's notes):
  - `ioproj_rseed1/2` and `ioproj_seed1` → the seed-0 `ioproj_out` single (no seeded ioproj_out single exists).
  - `neg3` → `neg15`, the single partner F designated. Multi neg15 ran at ~20 s/step, so multi used 3 per gold.
  - `S0_cap20k_onelabel` → the 10k single.
  - `ioprojrand` runs → singles without layers.
  - Old `_seedN` multi → single `_rseedN`.
- `C_*` runs: there is no C-series single run in scope. The closest is `clean_v3_abl2_qampari_C_single`, which predates 2026-10-13 and is therefore excluded from the catalogs: frozen, 2500 steps, clean_v3_hn, lr 1e-5, t 0.05, bidirectional, dev-selected step 500 with dev 31.8 / test 31.26, full-corpus scores in `results/phaseC/fullq_qampari_clean_v3_abl2_frozen_fa.driver.out`. The mismatches (10k steps, t 0.1, output layer) are noted per row. The C multi baseline `clean_v3_abl2_qampari_C_multi` (31.4 / 31.07) is also pre-10-13 and not in this catalog.

## Data issues found
1. **`rescore_qampari.csv` scores the `C_*` runs with round robin, not RRF.**
   - The `C_*` score dirs no longer have `test_steps.jsonl`. Their `test/qampari.jsonl` is `retrieval_inf.py`'s round-robin k = 5 fused list, which is what each dir's `test/eval_metrics.txt` scores.
   - F's headline (RRF k = 5) came from `test_kagg.json` / `fusion_eval.py` while the per-step lists still existed.
   - So the rescore rows `clean_v3_f_qampari_C_*` (k = 1, `single_or_fused`) equal `test_kagg.json`'s `round_robin` k = 5 values. Examples: C_seq_s1250 29.76 RR vs 31.45 RRF; C_hps025_s1750 32.96 vs 33.33.
   - Their `test_lowsim` / `test_large3` values are round robin too. I did not use them: `test_lowsim` is empty for all `C_*` rows, and `test_large3` comes from F's RRF fusion files.
   - An RRF low-sim score for the `C_*` runs cannot be recomputed from the saved files.
2. Logs of `C_masked`, `C_sat50` and `C_sat75`: their RESULT / RUN DONE lines are in `results/phaseC/phaseC.log` (their driver.out files hold only the progress lines). They agree with the PLAN.md status log.
3. The driver's per-embedding (best single query) scoring failed on the S0 multi runs (row-count assertion in `perstep_eval.py`) and on the two `ioprojrand` runs. RRF scores are unaffected.
4. Single rseed1 collapsed at step 10000 (dev 0.00 / test 0.00). Dev selection picked step 9000; `seed_report.md` excludes step 10000 from its means.
5. Sources disagree only in rounding (e.g. the F gap-plan report gives "35.03" vs the driver's 35.03). No conflicting numbers were found between the driver logs, `seed_report.json`, the fusion files, `geometry_seed_summary_sel.json` and the PLAN status log. The rescore `test_all` matches the driver for every S0 row.
6. `C_*` settings: the checkpoints and `opt.txt` are deleted. Steps (2500, or 10000 for `_10k`), lr 1e-5, temperature 0.05 (0.1 for `t01`), bidirectional attention, hard-negative ratio 0.5 and 1 negative come from the driver `extra` strings plus code defaults. The seed is the options default 0: no `--seed` was passed, and the S0 `opt.txt` files show 0 as the unannotated default.

## Excluded / not listed as rows
- Cancelled before training and never re-run on the C setup: `C_multi_onelabel`, `C_multi_ioprojrand`, `C_multi_onelabel_ioprojrand`.
  - These were the Track-1 Stage B runs, submitted 2026-10-23 and cancelled the same day when Stage A was moved to the S0 split.
  - The S0 versions (`S0_cap10k_onelabel`, `S0_cap10k_ioprojrand`, `S0_cap10k_onelabel_ioprojrand`) were run instead, on the S0_cap_10k base.
  - The Track-2 `C_cap10k_*` Stage B runs were also cancelled before training and left no files.
- Re-run under the same name, so not listed separately:
  - `results/phaseC/cancelled_2026-11-01/` (S0_cap10k_onelabel, S0_cap10k_ioprojrand: cancelled while pending);
  - `results/phaseC/_killed_20261116/` (ioproj_rseed2, single rseed1/2: partial runs killed when /scratch hit quota, retrained from scratch);
  - the S0_const_10k launch cancelled on 2026-10-29.
- Before 2026-10-13 (excluded): `clean_v3_abl2_qampari_C_multi` / `C_single` / `A_*` frozen baselines.
- Not session F's frozen-INF runs: the P-track paper-stack runs (`F_paper_stack_runs_2026-10-27.md`, category 1_repro) and the `clean_v3_n_qampari_*` runs from session N, including N's inf counterpart `clean_v3_n_qampari_S0_10k_onelabel` and the inf `olshuf` / LoRA runs.

## Sources consulted
- `reports/all_runs/SPEC.md`
- `reports/objective_audit_2026-10-13/PLAN.md` (plan, F status log 2026-10-13 to 11-18)
- `F_paper_gap_plan_2026-10-22.md` (all stage tables and seed results)
- `F_retriever_swap_handoff_2026-11-12.md`, `inference_fusion_2026-10-15.md` (skimmed via the status log)
- `results/README.md`, `results/phaseC/seed_report.md` / `.json`, `results/phaseC/geometry_seed_summary_sel.json` (+ `tools/geometry_seed_summary.py` for its tuple layout: [align_cos, q_pair_cos, n])
- every `results/phaseC/clean_v3_f_qampari_*.driver.out` and `phaseC.log`
- `checkpoints/qampari/clean_v3_f_qampari_*/opt.txt` (all S0 runs)
- the fusion json files listed above
- `results/phaseC/full/qampari/<run>_s<step>/{test_geom.json,test_kagg.json,test/eval_metrics.txt}`
- `reports/all_runs/rescore_qampari.csv` + `training/inf_retriever/tools/all_runs/rescore_lowsim.py`
- `training/inf_retriever/finetuning_multi_paper.py` docstring (flag meanings)
- `squeue`
