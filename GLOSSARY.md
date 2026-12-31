# Glossary: multi-query retrieval

Names used in runs, reports and messages. Add a new name here in the same change that introduces it.
**Every tag inside a run name (`causal`, `ioproj`, `2step`, `HN0.5`, …), the metric and the test sets are defined in
[`reports/all_runs/glossary.md`](reports/all_runs/glossary.md).** This page only has the names asked about most and those missing there.

## Asked about most

- **`onelabel`:** after every training step, a second update on a copy of the batch where each question keeps one gold passage. It trains the first query vector as a plain single query.
- **`one_label_shuffled`, `olshuf`:** the older version of the same idea. The extra update uses other, randomly drawn training questions. Flag `--mix_one_label_shuffled`; the current code uses `--one_label_step` (= `onelabel`).
- **`seed1` / `rseed1`:** `rseed` is a proper new seed. The older `seed` reruns only shift seed 0's batch order, so they are weak repeats and are left out of the means.
- **Single / multi:** one query vector per question / several, generated one after another (5 on QAMPARI, 2 on AmbigQA).
- **Low-sim:** the third of the test questions whose gold passages lie farthest apart (177 on QAMPARI, 275 on AmbigQA).
- **RRF / RR:** two ways to merge the lists of a multi run: reciprocal-rank fusion (our standard) / round robin (the paper's).

## Ladder and rungs [`reports/ladder_ambigqa_2026-11-22.md`]

The ladder turns the paper's recipe (P3) into our recipe (F) one change at a time. Its order is a, e, b, d, c:

| Rung | Change from the rung before |
|---|---|
| P3 | paper recipe: LoRA, randomly initialised input/output layers |
| a | input/output layers start as the identity |
| e | gradient clipping at 5.0 |
| b | full fine-tuning instead of LoRA |
| **d** | half of the negatives are hard negatives. **This is the recipe used in the final runs.** |
| c | F's schedule: 10k steps, checkpoint chosen by dev retrieval |

## Run names of the final experiments

`<family>_<encoder>_<mode>_lr<lr>_ep<epochs>[_1g][_s1|_s2]`

- **Family:** `agrid` = AmbigQA, frozen document encoder. `qgrid` = the same on QAMPARI. `ajoint` / `qjoint` = document encoder trained too.
- **Encoder:** `inf` = INF-Retriever, `nemo` = Nemotron, `qw3` = Qwen3-Embedding.
- **`_1g`:** rerun on 1 GPU. The earlier 2-GPU versions of these runs were superseded.
- **`_s1`, `_s2`:** seeds 1 and 2; no suffix (or `_s0`) is seed 0.
- **`_early`:** a second training of the same run (same settings and seed, not an exact copy) that keeps earlier checkpoints, scored at steps 4,000 and 7,000 (seed 0 also 10,000). `__step4000` after it is the checkpoint scored. Only the QAMPARI multi run with trained documents has these.
- **`phaseC_`** in front of a job or log name: the Slurm job of that run.

## Other

- **Multi3IR / ARE:** another group's paper and its name for this kind of retriever. Our port of their recipe is on branch `are-port`, folder `training/inf_retriever/tools/m3ir_port`.
- **MRecall@100:** share of questions for which every answer has at least one passage in the top 100.

## Figure 4 baselines [`reports/paper_repro_2026-10-23/REPORT.md`]

- **Query expansion (`qe`):** GPT keywords are added to the question, and the single-query model embeds it as one vector. One search.
- **Re-ranking (`mmr`):** reorders the single-query model's top 500 with MMR, which picks passages one at a time and trades relevance against similarity to those already picked. **λ** is the weight on relevance; λ = 1 means no re-ranking.
- **`mmr-code` / `mmr-cos`:** relevance = score divided by the question's top score, as in the paper's code / plain cosine, as in the paper's formula.
- **Tuning questions (`dev` in these file names):** the 10% of the training questions that training held out (498 AmbigQA, 3,192 QAMPARI). Used only to pick λ.
