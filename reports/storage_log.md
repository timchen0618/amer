# Storage log

Checkpoints deleted or pruned, and archive usage at the time. Add new entries at the end.
What was moved to `/archive`, and how to copy it back, is in the Storage section of `CLAUDE.md`.
For current usage, run `myquota`.

## 2026-11-26

- **Archive usage after the moves** (`myquota`, not re-measured by `find`): ~1.81 TB and ~16.6k of 20,000 files, i.e. ~3.4k file slots left.
- **Deleted 2026-11-26 (not archived):** all `*olshuf*` checkpoints (8 runs: `clean_v3_n_qampari_S0_{10k_onelabel,cap10k_onelabel,cap10k_onelabel_causal_v2,cap10k_onelabel_causal_rseed1,single_10k_2step,single_10k_2step_causal_v2}_olshuf*` on /scratch and `qw3_S0_cap10k_onelabel_olshuf_v2`, `qw3_S0_single_10k_2step_1gpu_olshuf` after they had been archived; ~56G; their scores remain in the registry) and three `ladder_d_*.dead_11261017` folders (42G). Other deleted checkpoints: the `f_qampari_C_*` objective-audit runs and most J runs, deleted in earlier cleanups, so they cannot be re-evaluated.
- **Pruned 2026-11-26 (A2a AmbigQA frozen-INF, user-approved):** in `checkpoints/ambigqa/lambig_multi_s{0,1,2}` only the registry-selected step is kept (`step-1500`, `step-1800`, `step-1200`); the other step of each (`step-1200`, `step-600`, `step-1500`; 3 x 6.7G) was deleted. The three `lambig_single_s*` runs already held only their selected step.

## 2026-12-22

Freed 380 GB on `/scratch`, user-approved. None of these four items is from this repository.

- **RL checkpoint, resume files only (57 GB):** the 2 `model_world_size_2_rank_*.pt` and 2 `optim_world_size_2_rank_*.pt` files of `rl_hc_runs/bcp_grpo_qwen3.5-4b_2gpu_21661051/checkpoints/global_step_80/actor`. Training can't resume from step 80; its final weights (`hf_merged`) are kept. Step 100 is untouched.
- **Hugging Face weights (183 GB):** `Qwen/Qwen3.5-122B-A10B-FP8` and `Qwen/Qwen3.5-27B`. Download again if needed.
- **Apptainer cache (56 GB):** the 90 files in `apptainer-cache/cache/oci-tmp`. Rebuilt when an image is pulled again.
- **Environments (84 GB):** `envs/bcp.ext3`, `envs/retriever.ext3`, `envs/searchr1.ext3`. Package lists: `/scratch/hc3337/envs/removed_envs_2026-12-22_packages.txt`. Scripts that load them no longer run.

Later the same day, 63 GB from `checkpoints/qampari/` (this repository), user-approved:

- **Superseded 2-GPU Nemotron runs (34 GB):** `qgrid_nemo_multi_{lr5e-6,lr1e-5,lr2e-5,lr5e-5}_ep60` and `qgrid_nemo_multi_{lr2e-5,lr5e-5}_ep120`. Their 1-GPU versions (`_1g`) are kept.
- **Untrained step-0 copies (29 GB):** `step-0` of `qjoint_single_lr2e-5_ep60_s0` and `_s2`; `step0_kept` of `qgrid_nemo_multi_lr2e-5_ep60_1g_s1`, `_s2` and `qgrid_qw3_multi_lr2e-5_ep120_1g_s1`.

Then 115 GB from `/scratch/hc3337/.cache/huggingface/` (outside this repository), user-approved:

- **Leftover weights (75 GB):** the 92 files in `hub/blobs` that belonged only to `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`. Its model folder was already gone. `projects/precomp/artifacts` needs it to regenerate its artifacts; download it again with `artifacts/jobs/prep_model.SBATCH`.
- **Dataset caches (29 GB):** `datasets/timchen0618___wikipedia_chunk_v5` (the corpus is still at `/scratch/hc3337/wikipedia_chunks/chunks_v5.tsv`) and `datasets/json/default-11de064537b9da00` (21M passages, the row count of wiki-18; that source is at `/archive/hc3337/wiki_searchr1/wiki-18.jsonl`). Both rebuild on the next `load_dataset`.
- **Download cache (11 GB):** `xet/*/chunk-cache`.

Then 100 GB from `checkpoints/qampari/` (this repository), chosen by the user:

- **Whole run (14 GB):** `clean_v3_f_qampari_S0_cap10k_ioprojrand` (steps 5000 and 7000), a bad run. Its scores in `results/phaseC/full/qampari/` and its registry row are kept; it can't be re-evaluated.
- **Second saved step of 12 runs (86 GB).** The step in the registry is kept for each; the deleted steps' scores stay in `results/phaseC/full/qampari/<run>_s<step>/`:

| Run | Deleted | Kept |
|---|---|---|
| `clean_v3_f_qampari_S0_const` | 2500 | 2250 |
| `clean_v3_f_qampari_S0_const_10k` | 5000 | 4000 |
| `clean_v3_f_qampari_S0_mult10_10k` | 4000 | 6000 |
| `clean_v3_f_qampari_S0_multi` | 1750 | 2250 |
| `clean_v3_f_qampari_S0_single` | 2250 | 2500 |
| `clean_v3_f_qampari_S0_single_10k` | 9000 | 10000 |
| `clean_v3_f_qampari_S0_single_10k_2step` | 8000 | 10000 |
| `clean_v3_f_qampari_S0_single_10k_2step_causal_lr2e5` | 9000 | 10000 |
| `clean_v3_f_qampari_S0_single_10k_2step_causal_rseed2` | 8000 | 10000 |
| `clean_v3_f_qampari_S0_single_10k_2step_causal_t003` | 5000 | 10000 |
| `clean_v3_f_qampari_S0_single_10k_2step_nohn` | 8000 | 10000 |
| `clean_v3_n_qampari_S0_single_10k_2step_1gpu_causal_ioproj_out_lora` | 9000 | 10000 |

Then 26 GB in about 163,500 files, mostly outside this repository, user-approved:

- **Debug logs (14 GB):** the 77 `wandb/run-*/logs/debug-internal.log` files in `.claude/worktrees/paper-repro` and `.claude/worktrees/f-paper-inf` (the W&B run files are kept), and 2 `debug-*.log` files in `projects/BrowseComp-Plus/.cursor`.
- **Compile caches (4.4 GB):** the contents of `/scratch/hc3337/.cache/vllm` and `.cache/triton`; rebuilt on use. `~/.cache/vllm` links to the first, so the folder itself stays. `.cache/tb_compile` is kept because `train_grpo.SBATCH` uses it.
- **Old editor servers (7.4 GB):** the programs, extensions and logs in `/scratch/hc3337/.cursor-server` and `.vscode-server`; reinstalled on connect. User data, including Cursor's local edit history (`data/User`), is kept.

Then 215 GB released without deleting content (outside this repository), user-approved:

- **Trimmed terminal logs:** 24 `recording.cast` / `terminus_2.pane` files in finished runs under `projects/terminal-bench/runs`. They had been cut to 10-21 MB but still held their old disk blocks (up to 69 GB each). Each was replaced by a byte-identical copy (SHA-256 checked, same modification time). List: section A of `/scratch/hc3337/tmp/cleanup_stale_paths.txt`. New runs can end up the same way, because `run_tb2.SBATCH` still cuts logs with `truncate`.

Then 44 GB of duplicate files, user-approved. Every pair was compared in full first; the copy named here stays:

- **Repeated training datasets (15.5 GB, 42 files):** the large arrow files in `llama-3b` and `llama-8b` under `paper_repro_data/training_datasets` and `projects/amer/training_datasets` are now relative links to the identical `llama-1b` files. Don't delete or move `llama-1b` on its own, and copy with `rsync -aL` if you need real files.
- **BrowseComp-Plus data (12.6 GB, 22 files):** in the worktrees `rl-test-pipeline`, `search-budget-mode` and `scout-prompt-improvement`, five files each are back to Git LFS placeholders; run `git lfs checkout` there to restore them. In `BrowseComp-Plus-verl-grpo`, the four run files are placeholders and `data/browsecomp_plus_decrypted.jsonl` is a link to `BrowseComp-Plus/data` (git shows it as a type change; don't commit that). In `backup_bcp`, two files are links to `BrowseComp-Plus/data/copy`.
- **BrowseComp-Plus corpus (6.6 GB):** `bcp_searchr1/browsecomp_plus_corpus.jsonl` is a link to `BrowseComp-Plus/data`; `projects/precomp/data/eval/browsecomp_plus/raw/corpus.jsonl` is deleted (same ids, texts and URLs in `unified/corpus.unified.jsonl`).
- **NQ and MS MARCO (9.3 GB):** `data/nq/nq-train/corpus.jsonl` is deleted (unzip `data/nq/nq-train.zip` to restore) and `data/msmarco/corpus.tsv` is deleted (same rows in `corpus.jsonl`).

## 2026-12-23

57 GB from `checkpoints/qampari/` (this repository), user-approved:

- **Unselected QAMPARI multi runs (14 folders):** `qgrid_nemo_multi_{lr5e-6,lr1e-5,lr5e-5}_ep60_1g`, `qgrid_nemo_multi_{lr5e-6,lr1e-5,lr2e-5,lr5e-5}_ep120_1g`, `qgrid_qw3_multi_{lr5e-6,lr1e-5,lr2e-5,lr5e-5}_ep60_1g` and `qgrid_qw3_multi_{lr5e-6,lr1e-5,lr5e-5}_ep120_1g`. The selected settings are kept with all their seeds: `qgrid_nemo_multi_lr2e-5_ep60_1g` and `qgrid_qw3_multi_lr2e-5_ep120_1g`. Dev scores (`results/ladder/<run>/`) and training logs (`sbatch_outputs/phaseC_<run>.out`) are kept too.

## 2026-12-24

8.6 GB from `checkpoints/qampari/` (this repository), user-approved:

- **Partial copies of QAMPARI Qwen3 multi seed 2 (2 folders):** `qgrid_qw3_multi_lr2e-5_ep120_1g_s2.dead_12221701` (the run a node reboot stopped at step 25,125 on 12-22) and `cut25125_qgrid_qw3_multi_lr2e-5_ep120_1g_s2` (its best checkpoint, copied for provisional scoring). The complete rerun `qgrid_qw3_multi_lr2e-5_ep120_1g_s2` replaces both and is kept.

Then 115.5 GB in 187,269 files, all outside this repository, user-approved:

- **SWE-Bench smoke-test checkpoints (114 GB):** `/scratch/hc3337/rl_hc_runs/swe_smoke_ro_a/checkpoints` (step 3) and `swe_smoke_rw_a/checkpoints` (step 2). Logs, episodes and rollouts are kept, and so is the exported model of the read-only test (`swe_smoke_ro_a/hf/step_3`). The read-write test had no exported model, so its weights are gone.
- **BrowseComp-Plus evaluation outputs (122,480 files, 0.9 GB):** `projects/BrowseComp-Plus/evals`. It was not in git. Scripts that read it, such as `analyze_plan_quality_correlation.py`, `submit_sft.sh` and `sft/axolotl/prepare_dataset.py`, need the evaluations rerun first. The `evals` link in the worktree `scout-prompt-improvement` now points nowhere.
- **Terminal-bench signal check (37,318 files, 0.2 GB):** `/scratch/hc3337/rl_hc_runs/tb_signal`, with its three summary JSON files. The headline numbers are still in `rl_hc/tb/NOTES.md`; `rl_hc/tb/reports/data/train_set_cascade/test_task_dir.py` read this folder and no longer works.
- **Set-aside terminal-bench trials (27,435 files, 0.4 GB):** `projects/terminal-bench/runs/_replaced` (1,837 trials in 73 runs). Each was rerun, except 140 that ended in model-server errors. `run_tb2.SBATCH` and `redo_handoff_trials.py` create the folder again when needed.

Then 148 GB from `checkpoints/qampari/` (this repository), user-approved:

- **Second saved steps of 21 QAMPARI multi runs (22 folders).** Rule: delete the step unless it beats the kept step by more than 1 point of test MRecall@100 (RRF, k=5). On dev the kept step is the better one in every run. Scores and retrieval results are kept. Five steps fail the rule and stay: `clean_v3_f_qampari_S0_10k_onelabel_causal` step 8000, and its `_seed1` step 8000, `_seed2` step 9000, `_ioproj_mlpin` step 8000 and `_seq_ioproj` step 8000.

| Run | Deleted step | Kept step | Test gap (deleted minus kept) |
|---|---|---|---|
| `clean_v3_f_qampari_S0_10k` | 9000 | 10000 | +0.38 |
| `clean_v3_f_qampari_S0_10k_onelabel_causal_lr2e5` | 9000 | 10000 | +0.38 |
| `clean_v3_f_qampari_S0_10k_onelabel_causal_neg3` | 9000 | 10000 | +0.18 |
| `clean_v3_f_qampari_S0_10k_onelabel_causal_rseed1` | 10000 | 9000 | +0.19 |
| `clean_v3_f_qampari_S0_10k_onelabel_causal_seq` | 9000 | 10000 | +0.00 |
| `clean_v3_f_qampari_S0_10k_onelabel_causal_seqused` | 9000 | 10000 | +0.75 |
| `clean_v3_f_qampari_S0_10k_onelabel_causal_t003` | 7000 | 6000 | +0.19 |
| `clean_v3_f_qampari_S0_cap` | 2250 | 2500 | +0.38 |
| `clean_v3_f_qampari_S0_cap10k_onelabel` | 9000 | 10000 | +0.37 |
| `clean_v3_f_qampari_S0_cap10k_onelabel_causal` | 9000 | 10000 | +0.57 |
| `clean_v3_f_qampari_S0_cap10k_onelabel_causal_ioproj_mlpin` | 10000 | 8000 | +0.56 |
| `clean_v3_f_qampari_S0_cap10k_onelabel_causal_rseed2` | 10000 | 9000 | +0.57 |
| `clean_v3_f_qampari_S0_cap10k_onelabel_causal_seed1` | 10000 | 9000 | +0.19 |
| `clean_v3_f_qampari_S0_cap10k_onelabel_causal_seed2` | 10000 | 9000 | +0.19 |
| `clean_v3_f_qampari_S0_cap10k_onelabel_causal_seq_ioproj` | 6000 | 10000 | +0.57 |
| `clean_v3_f_qampari_S0_cap10k_onelabel_causal_seqused` | 10000 | 8000 | +0.38 |
| `clean_v3_f_qampari_S0_cap10k_onelabel_causal_sequsedioproj` | 6000 | 10000 | +0.76 |
| `clean_v3_f_qampari_S0_cap_10k` | 9000 | 7000 | +0.19 |
| `clean_v3_n_qampari_S0_10k_onelabel_causal_lora_lr5e5` | 9000 | 10000 | +0.00 |
| `clean_v3_n_qampari_qw3_S0_10k_onelabel_ioproj` | 9000 | 7000 | +0.19 |
| `clean_v3_n_qampari_qw3_S0_10k_onelabel_ioproj` | 10000 | 7000 | -0.38 |
| `ladder_c_multi` | 10000 | 9000 | +0.38 |

Then about 2.49M files freed without deleting content (outside this repository), user-approved:

- **Terminal-bench snapshot store packed:** the 2,490,414 loose files under `projects/terminal-bench/runs/blobs/<2 hex digits>/` are now in 256 zips, `runs/blobs/<2 hex digits>.zip`. Each was read back from its zip and checked against its SHA-256 before the loose file was deleted. 150 files over 64 MiB (39 GB) stay loose. `tb_torch/blobstore.py` reads both. New scout runs add loose files again: run `sbatch jobs/pack_blobs.SBATCH` there when they pile up. To undo one folder: `unzip -q ab.zip -d ab`.
