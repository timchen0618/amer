## What is being measured

**Task.** Each question has several gold answers, and each answer is backed by one or more Wikipedia passages (a *gold cluster*). A retriever returns 100 passages for each question. QAMPARI questions have 5–8 answers. AmbigQA questions have 2–5 answers, one per reading of an ambiguous question.

**Metric: MRecall@100.** The percentage of test questions for which *every* gold cluster has at least one passage in the top 100. If a question has more than 100 clusters, it counts as covered when 100 are found. Every number in the tables is MRecall@100 on the **test** set, retrieved over the full 25.86M-passage Wikipedia corpus (`chunks_v5`).

**Test sets.**

| set | QAMPARI | AmbigQA |
|---|---|---|
| **all** | 531 questions (1 question = 0.19 points) | 827 questions |
| **low-sim** | 177 questions (1 question = 0.56 points) | 275 questions |

*Low-sim* is the paper's hard third: the questions whose gold passages lie farthest apart in the INF embedding space, so no single query vector sits close to all of them. It is the same subset for every run. QAMPARI frozen and joint runs were rescored on it from their saved per-question lists (`training/inf_retriever/tools/all_runs/rescore_lowsim.py`). The repro, P and ladder scorers already reported it.

**Untrained references.** INF-Retriever-v1-1.5B, untrained: QAMPARI test 24.48, low-sim 9.60; AmbigQA test 77.39, low-sim 67.64. Untrained Nemotron: QAMPARI test 18.64. Untrained Qwen3-Embedding: QAMPARI test 6.40.

## Models

- **Multi (`M5`, `M2`).** The query encoder generates k query vectors one after another. Each new vector is produced after feeding the previous one back in as an extra input token. Each vector retrieves its own top-500 list, and the k lists are merged into one top 100. QAMPARI uses k = 5, AmbigQA k = 2.
- **Single (`S`).** One query vector, ordinary dense retrieval. This is the baseline every multi run is compared against.
- **Frozen document encoder (tables Q1, Q2*, A*).** Only the query side is trained. Passages are embedded once by the untrained retriever.
- **Joint document encoder (table Q3).** Query and passage encoders are one shared model, trained together. Every evaluated checkpoint re-embeds the whole corpus.
- **AMER reproduction (Q1, A1).** The paper's own code (tag `paper-repro-v1`, from commit `fe0bd78`, plus the leak and corpus fixes): a LoRA-tuned LLM query encoder (Llama-3.2-1B/3B, Llama-3.1-8B, Qwen3-4B) with linear input/output layers into the frozen INF passage space.
- All other tables use the INF-Retriever training code `training/inf_retriever/finetuning_multi_paper.py` (the "F stack"), unless the row says otherwise.

## Columns

- **Run.** The run's name. The `clean_v3_{f,n,j,jf}_qampari_` and `repro_` prefixes are dropped; the full id is in `registry.csv`. *Mean of n seeds* rows give the mean ± sample std of the seed rows directly above them, which must share every setting.
- **Mode.** `M<k>` = multi with k vectors, `S` = single, `base` = untrained.
- **Schedule** (multi only). During training, each generated vector after the first is conditioned on a previous vector. That vector is either the gold passage embedding (*teacher forcing*) or the model's own previous output (*self-feeding*). The schedule gives the self-feeding probability over training (t = step, T = total steps):

  | label | rule | where |
  |---|---|---|
  | `ramp→1` | t/T: 0 at the start, 1 at the end | F's default ("no-cap") |
  | `ramp→1@50%`, `@75%` | reaches 1 at 50% / 75% of training, then stays at 1 | C-series ablations |
  | `ramp→.8` | min(t/T, 0.8) | paper scheduled sampling with multiplier 1 (repro AmbigQA, P3, ladder a–e) |
  | `fast→.8` | min(10·t/T, 0.8): 0.8 after 10% of training | paper scheduled sampling with multiplier 10 (repro QAMPARI), F's `cap` / `cap10k` |
  | `fast→1` | min(10·t/T, 1) | F's `mult10` |
  | `always` | 1 from the first step | paper "always-predicted", F's `const` |

- **Training.** Tuning (`LoRA` = rank-64 adapters on the query model; `FullFT` = all weights), learning rate, InfoNCE temperature τ, and total optimizer steps.
- **Extras.** Everything else that differs between runs, as `+`-joined tags:

  | tag | meaning |
  |---|---|
  | `causal` | the INF query encoder runs with a causal attention mask (it is bidirectional by default). LLMs and Qwen3 are causal anyway and are not tagged |
  | `ioproj` | learned linear input layer (on the fed-back vector) and output layer (on the query state), identity-initialised |
  | `ioprojrand` | the same layers randomly initialised, as in the paper's code |
  | `inproj` / `outproj` / `mlpin` | input layer only / output layer only / a 2-layer MLP as input layer. A single run has no fed-back input, so its version of `ioproj` is `outproj` |
  | `onelabel` | (multi) after every step, a second update on a one-gold version of the batch (k = 1), which trains the first vector as a plain single query. In the F stack it uses the batch's own questions |
  | `olshuf` | the same extra update, but on other, randomly drawn training questions (the legacy AMER variant, session N) |
  | `2step` | (single) a second update per step on a redraw of the same questions, so the single run gets the same number of updates as an `onelabel` multi run |
  | `seq` / `seqused` | sequential Hungarian loss: output t may not be matched to a gold already fed before it (blocks copying the fed input) / the same, with only already-used golds as negatives |
  | `masked` | the question's other golds are removed from the loss denominator |
  | `hps<w>` | Hungarian loss + w × a single-query loss on the first vector |
  | `detach` | no gradient flows through the fed-back output |
  | `fednorm` | fed-back vectors are rescaled to the mean token-embedding norm |
  | `HN0.5` / `noHN` | half of the negatives are mined hard negatives / random negatives only |
  | `neg3` / `neg15` | 3 negatives per gold (multi) / 15 per question (single); the default is 1 |
  | `clip5` | gradient-norm clipping at 5.0 |
  | `docstop<N>` | (joint) the passage encoder stops receiving gradient after step N |
  | `paperprompt` | the paper's "Retrieve a diverse set of documents…" instruction prompt (F's default has none) |
  | `trainmode` | (repro) dropout active during training; the paper's code trained with dropout off |
  | `b64` / `e188` | (repro 3B) global batch 64 for 120 epochs / a step-matched control at batch 100 for 188 epochs |
  | `1gpu` | 1 GPU × batch 100 instead of 2 × 50; the global batch is the same |

- **Data.** QAMPARI training data:
  - `S0`: seeded split of the cleaned train pool, 22,134 train / 2,459 dev questions with 5–8 golds; hard negatives mined by INF.
  - `S0nhn` / `S0qhn`: the same split with negatives mined by Nemotron / Qwen3.
  - `clean_v3_hn`: the older all-gold-count train set, with the 500-question dev set.
  - `repro_qampari` / `repro_ambigqa`: the AMER paper's training data with the test-leaked questions removed.

  AmbigQA F-recipe runs use `clean_v3_hn` AmbigQA (3,958 train / 500 dev), which has no test overlap.
- **Seed.**
  - `†`: an early "seed" rerun whose batch order is seed 0's, shifted by N epochs. It is a weak replicate and is left out of the means; the `rseed` reruns are the proper seeds.
  - `‡`: N's `olshuf_rseed1`, which has the same weakness.
- **Status.**
  - `done`; `running` / `queued` (results blank or partial); `failed` (cancelled before the end, kept for reference).
  - `ref`: a run from before 2026-10-13, listed only because it is the single counterpart of in-scope runs.
- **Selection** (how the test checkpoint was chosen; test is never used for selection). Format `<rule>@<step>`:
  - `DL`: lowest dev loss. Repro and P runs use the paper's validation loss at full self-feeding; F-stack runs use `eval_loss_sr1`.
  - `DR`: best dev MRecall@100, retrieved over the full corpus (RRF for multi).
  - The dev set is the training split's dev set: S0 dev (2,459 q), the cleanv2 dev500 for C and J, the repro 10% split, and AmbigQA dev 500.
  - `none`: the run had only cheap in-training evals and no test.
- **Test all / Test low-sim.** The headline numbers. For multi runs the k lists are merged with **RRF** (reciprocal-rank fusion, c = 60), the F stack's standard.
- **RR all / low-sim.** The same multi run merged by **round robin**: take each list's first passage, then each list's second, and so on, skipping duplicates. This is the paper's original aggregation.
  - For the AmbigQA F-recipe multi runs, RR picks its own dev-best step, which can differ from the RRF step.
  - For the C-series runs only the round-robin list survives, so their RRF low-sim cell is empty.
- **Single counterpart.** The one single run that matches the multi run on everything except multi-only settings. The multi-only settings are k, schedule, aggregation, the input layer, the multi loss variants, `onelabel` vs `2step`, `detach` and `fednorm`. Where no exact match exists, the closest is used and the row's notes say what differs (click a row on the HTML page).
- **Gap all / Gap low-sim.** Multi (RRF) minus its single counterpart, in points. Positive means multi wins. In a mean row it is the mean of the per-seed gaps.
- **Query cos.** Mean pairwise cosine between a question's k generated query vectors, averaged over test questions. Lower means the vectors point in more different directions.
- **Target-doc cos** (joint runs). Mean pairwise cosine between a question's gold passages (the first passage of each cluster) in that checkpoint's own passage space. Joint training reshapes the space: random passage pairs fall from 0.74 cosine in the frozen INF space to about 0.02–0.08. So compare this column only within table Q3. The frozen INF value is 0.855.
