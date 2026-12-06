# All-runs registry: spec for the cataloguing agents (2026-11-22)

Goal: one CSV row per (run, seed) for every experiment in this repo **launched on or after 2026-10-13**.
The user's report has these tables:
1. AMER reproduction (paper stack: LoRA Llama-1B/3B/8B, Qwen3-4B, precomputed frozen INF doc embeddings).
2. Frozen document encoder, one table per query-encoder/retriever: 2a INF-Retriever-v1-1.5B, 2b Nemotron, 2c Qwen3-Embedding.
3. Trained (joint) document encoder.
QAMPARI and AmbigQA are separate sections.

## Exclusions
- Anything launched before 2026-10-13: `clean_v3_abl*`, `clean_v3_abl2*`, `grid_*`, `phaseC_*` (old phase C), `results/finetuned/*`, the old 12.24 base. Check the `.trainjob` / `.driver.out` mtime or the report date if unsure.
- `*_smoke`, `BAD_*`, `*_killed_*`, `cancelled_*` (list cancelled/killed runs in notes only if they were never re-run).

## CSV columns (write exactly these headers; leave a cell empty if unknown, never guess)
| column | meaning |
|---|---|
| run_id | canonical run name (directory/run name without `clean_v3_` prefix is fine, but must be unique and greppable) |
| section | `QAMPARI` or `AmbigQA` |
| category | `1_repro`, `2a_inf`, `2b_nemotron`, `2c_qwen3`, `3_joint` |
| query_model | e.g. `INF-1.5B`, `Llama-3.2-1B`, `Nemotron`, `Qwen3-Emb` |
| mode | `M` (multi, k query vectors) or `S` (single, 1 vector) |
| k | number of query vectors at test (QAMPARI multi is usually 5) |
| schedule | how many teacher-forced vs. self-fed inputs during training: `cap`, `linear`, `const`, `full-samp`, `SS` (paper scheduled sampling), `-` for single. Use the term the run name/opt.txt uses and explain new terms in notes |
| steps | total training steps |
| tuning | `LoRA` or `FullFT` |
| lr | learning rate |
| temp | InfoNCE temperature |
| extras | short `+`-joined tags for anything else that distinguishes the run: `onelabel`, `olshuf`, `causal`, `bidir`, `ioproj`(identity-init), `ioprojrand`, `inproj`, `outproj`, `seq`(sequential Hungarian), `seqused`, `hps<w>`, `masked`, `sat<p>`, `detach`, `fednorm`, `clip5`, `HN<w>`, `noHN`, `neg<n>`, `docstop<step>`, `1gpu`, etc. Explain every tag you use in your notes file |
| data | training split tag: `S0`, `S0nhn`, `S0qhn`, `clean_v3_hn`, paper repro data, etc. |
| seed | 0/1/2 (note whether `seed` vs `rseed` naming means different things) |
| status | `done`, `running`, `queued`, `planned`, `failed` |
| sel_rule | how the reported checkpoint is chosen: `DL` = lowest dev loss, `DR` = best full-dev MRecall@100, `Last` = final step, or describe |
| sel_step | the selected step |
| agg | `RRF` or `RR` (for M); `-` for S |
| test_all | QAMPARI/AmbigQA test MRecall@100 at sel_step, as already recorded (do NOT recompute) |
| test_lowsim | paper low-sim subset (177 q QAMPARI / 275 q AmbigQA) if already recorded; else empty (we rescore centrally) |
| test_large3 | F's large third (168 q) if recorded |
| dev | dev MRecall@100 at sel_step if recorded |
| single_counterpart | for M rows: the run_id of the ONE single run that matches on everything except multi-only settings (k, schedule, aggregation). Same query model, data, tuning, lr, steps, temp, extras, seed, selection rule. If none matches exactly, give the closest and say what differs in notes |
| score_dir | for QAMPARI runs with saved lists: `results/phaseC/full/qampari/<run>_s<sel_step>` (verify it exists and has `test_steps.jsonl` or `test/qampari.jsonl`); also any other dir holding per-question outputs |
| query_cos | mean pairwise cosine of the k query vectors on test, if recorded (geometry files: `*/test_geom.json`, `results/phaseC/geometry_seed_summary_sel.json`, ladder `qsim.json`) |
| target_doc_cos | joint runs only: mean pairwise cosine between the gold documents of a question under that run's doc encoder, if recorded |
| source | file(s) the numbers came from (path + section/line) |
| notes | anything an outsider needs |

## Rules
- Read-only. Do not modify any existing file. Write only your own outputs in `reports/all_runs/`.
- Login node: no Python that imports numpy/torch or reads large files; no singularity. `cat`/`grep`/`sed`/`ls`/`jq` on small files (reports, opt.txt, driver.out, json summaries) are fine. If you truly need computation, `srun --account=torch_pr_152_echoi --time=00:20:00 --mem=16G ...` (never pass --partition).
- Numbers must come from files. If two sources disagree, use the most recent and mention both in notes.
- Running/queued runs: get them from `squeue -u $USER`, queue scripts (`results/ladder/queue*`, `results/jf/*`, `tools/jf/`, `results/phaseC/*queue*`) and PLAN/status logs. Give their settings and leave results empty.
- Output: `reports/all_runs/catalog_<letter>.csv` and `reports/all_runs/catalog_<letter>_notes.md` (tag glossary, ambiguities, sources consulted, anything you were unsure about).
