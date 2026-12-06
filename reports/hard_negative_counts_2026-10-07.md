# Hard negatives per training example: current counts and a TODO (2026-10-07)

**Status: known gap, not fixed.** The target is exactly 30 mined hard negatives for every training
example (`--max_hard 30`). Today 95-97% of examples reach 30; the rest have fewer, a few have none.

## 1. Measured counts

Data: `data/training/clean_hn/{qampari,ambigqa}/train_data.jsonl`, built 2026-09-28 by
`training/inf_retriever/tools/phaseC_mine_hard_negatives.py` as of commit `4298660`. This is the data the
24-run grid (`grid_*` runs) trained on with `--negative_hard_ratio 0.5`. The number is
`len(example["hard_negative_ctxs"])` per training example.

| | QAMPARI | AmbigQA |
|---|---|---|
| Training examples | 25,047 | 3,958 |
| Mean hard negatives per example | 29.6 | 29.3 |
| Median | 30 | 30 |
| Exactly 30 (the cap) | 97.4% | 95.0% |
| Fewer than 30 | 2.6% | 5.0% |
| Fewer than 10 | 263 | 46 |
| Zero (none) | 79 | 12 |
| Min / max | 0 / 30 | 0 / 30 |

Measured on a compute node on 2026-10-07 with a small script that reads each line, parses the JSON and
counts `hard_negative_ctxs`. Only these summary statistics were recorded: no full histogram, and no
count for the intermediate range (for example fewer than 5).

Related number from the miner's own summary line for the **v2** QAMPARI data (Oct 3,
`sbatch_outputs/clean_v2_downstream.out`; the miner code is unchanged since `4298660`):

> qampari: 25869 examples, 29.6 hard negatives each on average; dropped 41981 gold, 93377
> same-title/answer-entity and 138714 answer-containing candidates; 82 examples got none

Not measured: the `clean_v3_hn` data (`data/training/clean_v3_hn`, used by the `clean_v3_abl*` rounds), and
the AmbigQA v2/v3 data. Re-run the counting script on them before relying on these numbers.

## 2. How the miner decides how many to keep

For each training question the miner takes the base retriever's **top-100** passages
(`results/phaseC/mining/<ds>_*_base_top100.jsonl`) and walks them in rank order:

1. Skip the first `--skip_top 3` ranks (likely unlabelled positives).
2. Drop a candidate whose id is a gold id.
3. Drop a candidate whose normalized title is in `blocked_titles(ex)`: the gold passages' titles plus the
   answer entities (QAMPARI: `answer_text`, `original_answer`, aliases; AmbigQA: answer strings).
4. Drop a candidate whose text contains an answer string (the `eval.py` matcher, `has_answer`).
5. Keep the rest, stopping at `--max_hard 30`.

So each example starts with at most 97 candidates (100 minus the skipped 3). An example ends up below 30
when more than 67 of those 97 are removed by steps 2-4. The title filter (step 3) was added in `4298660`
because the Sept 27 audit found 3.6% (QAMPARI) and 10% (AmbigQA) of hard negatives were other chunks of a
gold article.

**Why individual examples fall short is not yet known.** The miner only keeps aggregate drop counts. A
likely cause is questions with many answers, where answer-text and answer-entity filters remove most of the
top-100, and AmbigQA's extra same-article chunks. This is a guess; it has not been measured per example.

## 3. What training does with a short pool

Since `0cbefb3` (Oct 3), hard negatives are drawn per negative slot without replacement and capped at the
pool size, and the remaining slots are filled with random negatives. Slots per example are
`negative_ctxs x k` (k = number of golds), with each slot hard with probability `--negative_hard_ratio`
(0.5). So an example needs about k/2 hard negatives per step, not 30; the 30-long list is a pool that is
sampled from. A short pool therefore means that example gets more random negatives than intended. It does
not crash. How much this matters for results has not been tested.

## 4. How to get to exactly 30 (options, none implemented)

Raising the count means keeping the false-negative filters, so the fix is to mine deeper, not to relax them.

1. **Mine deeper.** Rerun base retrieval for the training questions with top-200 or top-300 instead of
   top-100 (retrieval cost grows with it) and let the miner scan further. Cheapest change; may still leave a
   few examples short.
2. **Mine deeper only for short examples.** Find examples below 30, retrieve a larger list just for them,
   and merge. Cheaper than redoing all questions.
3. **Lower `--skip_top`** (3 to 0-1). Small gain, and it weakens the unlabelled-positive guard.
4. **Last resort: fill the remainder with random negatives that pass the same filters.** This gets a
   guaranteed 30 but mixes in non-hard negatives, which would blur the meaning of "hard".
5. **Add a hard assert** in the miner that fails (or logs per-example reasons) when an example has fewer than
   30, so the shortfall stops being silent. The miner currently only prints a summary line.

Suggested order: add per-example drop-reason counts to the miner (cheap, tells us which filter is
responsible), then do option 1 or 2, then enforce the assert.

## 5. Where this lives in the code

- Miner: `training/inf_retriever/tools/phaseC_mine_hard_negatives.py` (`--max_hard`, `--skip_top`,
  `blocked_titles`, summary print at the end of `main`).
- Per-slot draw: `training/inf_retriever/src/finetuning_data.py` (`Dataset.__getitem__`, `--negative_hard_ratio`).
- Earlier related findings: `reports/code_data_audit_2026-09-27.md` (D4: hard-negative false negatives) and
  `reports/code_audit_2026-09-28.md` (L1, L2: per-slot draw).
