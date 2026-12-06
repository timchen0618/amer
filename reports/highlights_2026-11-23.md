# Highlight runs: per-vector MRecall, query–target similarity, rho (QAMPARI)

2026-11-23. Companion to the all-runs report (`reports/all_runs_2026-11-22.md`). Status: complete (QAMPARI sections 1–3 and summary; AmbigQA section 4).

**The question.** The AMER reproduction shows multi > single on QAMPARI. Our own runs (the F recipe on INF-Retriever, and the Nemotron / Qwen3 runs) show multi < single. Which measurable difference explains this?

## Runs

All runs are on QAMPARI test (531 questions; low-sim = the paper's 177 hard questions). Multi runs use k = 5 query vectors, merged by RRF. "n" = number of seeds averaged; ± is the sample std over seeds. Each multi seed is compared with the single run of the same seed.

| Group | Runs | Passage space (frozen) |
|---|---|---|
| F single | `S0_single_10k_2step_causal`, seeds 0 / rseed1 / rseed2 | INF-Retriever |
| F multi, linear | `S0_10k_onelabel_causal` ×3 seeds (schedule ramp→1) | INF-Retriever |
| F multi, cap | `S0_cap10k_onelabel_causal` ×3 seeds (schedule fast→.8) | INF-Retriever |
| F multi, linear + io layers | `S0_10k_onelabel_causal_ioproj` ×3 seeds | INF-Retriever |
| Nemotron single / multi | `nemo_S0_single_10k_2step` / `nemo_S0_10k_onelabel_ioproj` | Nemotron |
| Qwen3 single / multi | `qw3_S0_single_10k_2step_1gpu` / `qw3_S0_10k_onelabel_ioproj` | Qwen3-Embedding |
| AMER repro, 4 LMs | `{llama-1b, llama-3b, qwen3-4b, llama-8b}_{single, multi_SS_srm10}`, seeds 0–2 | INF-Retriever |

Every run's headline score was recomputed from its saved lists and matches the registry exactly (40 / 40). Code: `training/inf_retriever/tools/highlights/` (`runs.py`, `perq.py`, `geom.py`, `tables.py`); outputs in `results/highlights/`.

## 1. Per-vector MRecall: where does the multi–single gap come from?

**What it measures.** A multi run produces 5 query vectors per question. Each vector retrieves its own top-100 list on its own:
- *Vec j* is the MRecall@100 of vector j's list alone, before any merging.
- *Merged (RRF)* is the headline score.

That lets us split the headline gap to the single run into two parts:
- **First-vector effect = vec 1 − single.** Is the multi model's first vector a better or worse single query than the single model's query?
- **Merge effect = RRF − vec 1.** Does adding vectors 2–5 to vector 1's list help? Their documents replace vector 1's lower-ranked ones in the top 100.

Two reference columns show the headroom:
- *Best vector*: a question counts if any one vector covers all its golds by itself.
- *Union*: all five top-100 lists pooled, a 500-passage budget. It is an upper bound for any way of merging the five lists into one top 100.

*Wins / losses* count the questions only multi gets fully covered, or only single does.

### Full test (531 q)

| Multi run | n | Single | Vec 1 | Vec 2 | Vec 3 | Vec 4 | Vec 5 | Merged (RRF) | First-vector effect | Merge effect | Gap (RRF − single) | Best vector | Union | Wins / losses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F multi, linear | 3 | 35.1 ± 0.2 | 34.6 ± 1.0 | 11.9 ± 2.1 | 19.3 ± 1.2 | 14.5 ± 1.9 | 18.9 ± 3.6 | 33.3 ± 0.6 | −0.5 ± 1.2 | **−1.3 ± 0.8** | −1.8 ± 0.8 | 37.6 ± 1.3 | 41.7 ± 1.3 | 11 / 21 |
| F multi, cap | 3 | 35.1 ± 0.2 | 34.4 ± 0.7 | 18.2 ± 1.9 | 12.2 ± 2.2 | 10.7 ± 1.6 | 12.1 ± 2.5 | 32.2 ± 2.0 | −0.7 ± 0.7 | **−2.2 ± 1.6** | −2.9 ± 2.1 | 37.3 ± 1.3 | 41.2 ± 1.0 | 10 / 25 |
| F multi, linear + io layers | 3 | 35.1 ± 0.2 | 35.2 ± 0.5 | 10.0 ± 2.6 | 16.3 ± 2.2 | 15.1 ± 2.8 | 17.8 ± 3.0 | 32.7 ± 1.4 | +0.1 ± 0.3 | **−2.5 ± 1.2** | −2.4 ± 1.2 | 37.9 ± 0.8 | 40.9 ± 0.7 | 9 / 22 |
| Nemotron multi, linear + io layers | 1 | 34.8 | 34.5 | 5.3 | 8.8 | 7.0 | 11.3 | 31.3 | −0.4 | **−3.2** | −3.6 | 36.5 | 40.3 | 16 / 35 |
| Qwen3 multi, linear + io layers | 1 | 18.3 | 16.6 | 1.7 | 3.2 | 4.5 | 4.7 | 14.5 | −1.7 | **−2.1** | −3.8 | 17.3 | 21.5 | 5 / 25 |
| AMER repro Llama-3.2-1B | 3 | 13.9 ± 1.0 | 15.8 ± 1.1 | 7.9 ± 1.6 | 6.1 ± 1.2 | 7.7 ± 0.8 | 8.2 ± 0.9 | 17.4 ± 1.1 | **+1.9 ± 2.0** | +1.6 ± 0.2 | +3.5 ± 2.0 | 18.7 ± 0.6 | 24.5 ± 0.8 | 31 / 12 |
| AMER repro Llama-3.2-3B | 3 | 19.1 ± 0.4 | 18.7 ± 0.5 | 10.5 ± 0.8 | 11.2 ± 1.9 | 7.5 ± 1.6 | 7.5 ± 0.5 | 19.3 ± 0.6 | −0.4 ± 0.9 | +0.6 ± 0.7 | +0.2 ± 0.6 | 22.0 ± 1.1 | 27.8 ± 1.2 | 22 / 21 |
| AMER repro Qwen3-4B | 3 | 14.3 ± 0.4 | 17.9 ± 0.8 | 6.0 ± 1.0 | 7.2 ± 2.6 | 9.3 ± 1.7 | 7.9 ± 1.6 | 17.9 ± 0.7 | **+3.6 ± 0.9** | +0.0 ± 0.2 | +3.6 ± 0.8 | 20.3 ± 0.9 | 24.9 ± 0.9 | 32 / 13 |
| AMER repro Llama-3.1-8B | 3 | 24.0 ± 1.5 | 25.0 ± 1.1 | 8.2 ± 0.3 | 9.9 ± 1.8 | 10.4 ± 0.3 | 10.2 ± 1.1 | 25.4 ± 0.4 | +1.0 ± 2.5 | +0.3 ± 0.9 | +1.3 ± 1.9 | 28.5 ± 0.5 | 35.7 ± 0.4 | 27 / 20 |

### Low-sim (177 q)

| Multi run | n | Single | Vec 1 | Vec 2 | Vec 3 | Vec 4 | Vec 5 | Merged (RRF) | First-vector effect | Merge effect | Gap (RRF − single) | Best vector | Union | Wins / losses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F multi, linear | 3 | 25.2 ± 0.3 | 25.2 ± 0.3 | 6.8 ± 1.1 | 8.7 ± 2.3 | 7.2 ± 0.9 | 9.0 ± 3.4 | 25.0 ± 0.3 | +0.0 ± 0.6 | −0.2 ± 0.3 | −0.2 ± 0.3 | 27.3 ± 0.7 | 29.9 ± 0.6 | 3 / 4 |
| F multi, cap | 3 | 25.2 ± 0.3 | 24.5 ± 2.0 | 7.5 ± 1.3 | 4.9 ± 2.0 | 6.2 ± 4.0 | 3.8 ± 1.7 | 24.9 ± 2.5 | −0.8 ± 1.7 | +0.4 ± 0.9 | −0.4 ± 2.3 | 25.6 ± 2.3 | 29.2 ± 1.4 | 2 / 3 |
| F multi, linear + io layers | 3 | 25.2 ± 0.3 | 26.2 ± 0.7 | 3.4 ± 1.7 | 7.5 ± 3.1 | 8.1 ± 3.1 | 9.4 ± 2.8 | 24.5 ± 0.9 | +0.9 ± 0.3 | −1.7 ± 0.6 | −0.8 ± 0.7 | 27.5 ± 0.3 | 29.4 ± 1.5 | 3 / 4 |
| Nemotron multi, linear + io layers | 1 | 24.9 | 22.6 | 2.3 | 4.0 | 2.8 | 5.1 | 23.2 | −2.3 | +0.6 | −1.7 | 23.2 | 26.6 | 4 / 7 |
| Qwen3 multi, linear + io layers | 1 | 13.0 | 12.4 | 0.6 | 0.6 | 1.1 | 1.1 | 10.2 | −0.6 | −2.3 | −2.8 | 12.4 | 14.7 | 1 / 6 |
| AMER repro Llama-3.2-1B | 3 | 3.8 ± 0.3 | 8.7 ± 1.4 | 1.3 ± 0.7 | 1.7 ± 0.6 | 2.1 ± 0.9 | 1.9 ± 0.9 | 11.7 ± 1.3 | **+4.9 ± 1.2** | **+3.0 ± 1.8** | +7.9 ± 1.5 | 9.8 ± 1.2 | 18.3 ± 1.4 | 14 / 0 |
| AMER repro Llama-3.2-3B | 3 | 9.6 ± 1.5 | 10.0 ± 1.7 | 3.2 ± 0.9 | 1.9 ± 0.9 | 2.4 ± 0.9 | 1.7 ± 1.1 | 12.2 ± 1.4 | +0.4 ± 2.3 | **+2.3 ± 1.5** | +2.6 ± 0.9 | 12.1 ± 1.4 | 20.2 ± 1.2 | 9 / 5 |
| AMER repro Qwen3-4B | 3 | 5.3 ± 0.3 | 10.4 ± 1.6 | 1.5 ± 0.3 | 1.1 ± 1.1 | 2.4 ± 0.7 | 0.6 ± 0.0 | 10.2 ± 1.1 | **+5.1 ± 2.0** | −0.2 ± 0.9 | +4.9 ± 1.4 | 11.9 ± 1.5 | 17.3 ± 1.4 | 12 / 3 |
| AMER repro Llama-3.1-8B | 3 | 18.8 ± 1.7 | 18.6 ± 1.1 | 1.5 ± 1.4 | 3.0 ± 0.9 | 2.8 ± 0.6 | 2.8 ± 0.0 | 20.1 ± 1.7 | −0.2 ± 2.8 | +1.5 ± 2.4 | +1.3 ± 1.7 | 20.2 ± 0.9 | 26.9 ± 1.4 | 6 / 3 |

### What this tells us

1. **The AMER gains come mostly from the first vector, not from the extra vectors.**
   - For Llama-1B and Qwen3-4B, vector 1 alone beats the single run by +1.9 and +3.6 points on the full test (+4.9 and +5.1 on low-sim). That is most of the headline gap.
   - Vectors 2–5 only matter where the merge effect is positive: 1B (+1.6) and 3B (+0.6). For Qwen3-4B and 8B, RRF ≈ vector 1.
   - The repro singles are weak: 13.9–24.0, all below untrained INF-Retriever (24.48). The multi model's first vector is simply a better-trained single query.
   - *Likely cause (hypothesis, not tested here):* the repro multi runs train with the paper's extra one-label update (two updates per step, one of them training vector 1 as a plain single query). The repro single runs get one update per step. The F singles get a matched second update (`2step`), which removes this advantage. The earlier finding that the legacy one-label step widens multi gaps (session N) fits this.
2. **In our runs, the first vector is as good as the single run, and merging then costs points.**
   - F vector 1 ≈ the single (34.4–35.2 vs 35.1). The merge effect is −1.3 to −2.5 on the full test, and −2.1 to −3.2 for Nemotron / Qwen3.
   - Vectors 2–5 are weak retrievers on their own: 10–19 on the full test vs 35 for vector 1. Their passages displace vector 1's ranks ~60–100, which held golds more often than the new passages complete a question.
   - On low-sim, F's merge effect is near zero (−0.2, +0.4, −1.7). Even on the questions the method targets, the extra vectors don't add coverage that vector 1 lacks.
3. **The headroom is similar in both setups; merging uses it in the repro and not in F.**
   - Pooling all five lists adds roughly the same amount over vector 1 in both: +6 to +7 points in F (41 vs 35) and +6 to +11 in the repro.
   - So F's later vectors *do* retrieve golds vector 1 misses, about as often as the repro's do. But F's vector 1 list is already strong, so making room in the top 100 costs more than it gains.
   - The difference is the strength of the list being displaced, not whether vectors 2–5 find new golds.
4. **Win/loss counts agree.** Repro: 22–32 wins vs 12–21 losses on the full test, and 1B low-sim 14 vs 0. F: 9–11 wins vs 21–25 losses. Nemotron 16 vs 35, Qwen3 5 vs 25.

## 2. Query–target similarity: are the multi vectors closer to the gold passages?

**What it measures.** This is the same analysis as session F's `target_coverage.py` (2026-11-16), extended to Nemotron and Qwen3 and to low-sim. Each question has several *targets* (gold clusters). A target's similarity to a query vector is the cosine to the closest passage in the cluster. Per question it is averaged over targets, then over questions:
- **Closest:** each target scores its cosine to the nearest of the k vectors. "Is every target near *some* vector?" For a single run this is just the mean cosine over targets.
- **Hungarian:** targets are matched one-to-one to vectors (max total cosine). Targets left over (more targets than vectors) take their closest vector. "Do the vectors specialise, a different vector for each target?"
- **q-random:** the mean cosine of the run's query vectors to 20k random passages, a baseline for how close a random passage looks.
- **Lift:** the score minus q-random.
- **Multi − single:** the multi run's lift minus its single counterpart's, by seed.
- **Query pair cos:** the mean cosine between a question's k vectors (1 = all the same vector).

Cosines are only comparable within one passage space (INF, Nemotron and Qwen3 spaces differ).

### Full test

| Run | Space | n | q-random | Closest | Hungarian | Lift closest | Lift Hungarian | Multi − single, closest lift | Multi − single, Hungarian lift | Query pair cos |
|---|---|---|---|---|---|---|---|---|---|---|
| F single | inf | 3 | −0.011 ± 0.001 | 0.259 ± 0.001 | 0.259 ± 0.001 | 0.270 ± 0.000 | 0.270 ± 0.000 | | | |
| F multi, linear | inf | 3 | −0.007 ± 0.002 | 0.274 ± 0.002 | 0.256 ± 0.002 | 0.281 ± 0.000 | 0.262 ± 0.001 | +0.010 ± 0.000 | −0.008 ± 0.001 | 0.758 ± 0.004 |
| F multi, cap | inf | 3 | −0.008 ± 0.000 | 0.271 ± 0.002 | 0.252 ± 0.003 | 0.279 ± 0.002 | 0.260 ± 0.002 | +0.008 ± 0.002 | −0.011 ± 0.002 | 0.699 ± 0.013 |
| F multi, linear + io layers | inf | 3 | −0.009 ± 0.002 | 0.271 ± 0.002 | 0.254 ± 0.005 | 0.280 ± 0.002 | 0.262 ± 0.006 | +0.009 ± 0.002 | −0.008 ± 0.006 | 0.746 ± 0.048 |
| Nemotron single | nemotron | 1 | −0.007 | 0.395 | 0.395 | 0.402 | 0.402 | | | |
| Nemotron multi, linear + io layers | nemotron | 1 | −0.007 | 0.405 | 0.375 | 0.411 | 0.382 | +0.009 | −0.021 | 0.584 |
| Qwen3 single | qwen3 | 1 | 0.018 | 0.403 | 0.403 | 0.385 | 0.385 | | | |
| Qwen3 multi, linear + io layers | qwen3 | 1 | 0.017 | 0.417 | 0.392 | 0.400 | 0.375 | +0.015 | −0.010 | 0.637 |
| AMER repro Llama-3.2-1B single | inf | 3 | −0.006 ± 0.001 | 0.247 ± 0.001 | 0.247 ± 0.001 | 0.253 ± 0.001 | 0.253 ± 0.001 | | | |
| AMER repro Llama-3.2-1B multi | inf | 3 | −0.002 ± 0.001 | 0.255 ± 0.001 | 0.242 ± 0.001 | 0.257 ± 0.000 | 0.244 ± 0.001 | +0.004 ± 0.001 | −0.008 ± 0.002 | 0.772 ± 0.005 |
| AMER repro Llama-3.2-3B single | inf | 3 | −0.002 ± 0.003 | 0.248 ± 0.001 | 0.248 ± 0.001 | 0.250 ± 0.004 | 0.250 ± 0.004 | | | |
| AMER repro Llama-3.2-3B multi | inf | 3 | 0.001 ± 0.001 | 0.260 ± 0.002 | 0.248 ± 0.001 | 0.259 ± 0.001 | 0.247 ± 0.001 | +0.009 ± 0.003 | −0.003 ± 0.003 | 0.763 ± 0.013 |
| AMER repro Qwen3-4B single | inf | 3 | −0.006 ± 0.001 | 0.250 ± 0.001 | 0.250 ± 0.001 | 0.256 ± 0.002 | 0.256 ± 0.002 | | | |
| AMER repro Qwen3-4B multi | inf | 3 | −0.003 ± 0.000 | 0.257 ± 0.002 | 0.245 ± 0.002 | 0.260 ± 0.002 | 0.248 ± 0.002 | +0.005 ± 0.004 | −0.007 ± 0.003 | 0.767 ± 0.005 |
| AMER repro Llama-3.1-8B single | inf | 3 | −0.007 ± 0.000 | 0.258 ± 0.002 | 0.258 ± 0.002 | 0.266 ± 0.002 | 0.266 ± 0.002 | | | |
| AMER repro Llama-3.1-8B multi | inf | 3 | −0.004 ± 0.001 | 0.269 ± 0.001 | 0.255 ± 0.002 | 0.273 ± 0.000 | 0.259 ± 0.001 | +0.008 ± 0.002 | −0.007 ± 0.003 | 0.691 ± 0.003 |

### Low-sim

| Run | Space | n | Closest | Hungarian | Lift closest | Lift Hungarian | Multi − single, closest lift | Multi − single, Hungarian lift | Query pair cos |
|---|---|---|---|---|---|---|---|---|---|
| F single | inf | 3 | 0.232 ± 0.001 | 0.232 ± 0.001 | 0.243 ± 0.000 | 0.243 ± 0.000 | | | |
| F multi, linear | inf | 3 | 0.250 ± 0.002 | 0.236 ± 0.002 | 0.257 ± 0.001 | 0.242 ± 0.001 | +0.014 ± 0.001 | −0.000 ± 0.001 | 0.761 ± 0.006 |
| F multi, cap | inf | 3 | 0.248 ± 0.001 | 0.233 ± 0.002 | 0.255 ± 0.001 | 0.241 ± 0.001 | +0.013 ± 0.001 | −0.002 ± 0.001 | 0.693 ± 0.013 |
| F multi, linear + io layers | inf | 3 | 0.247 ± 0.003 | 0.233 ± 0.005 | 0.255 ± 0.002 | 0.242 ± 0.005 | +0.012 ± 0.002 | −0.001 ± 0.005 | 0.747 ± 0.052 |
| Nemotron single | nemotron | 1 | 0.369 | 0.369 | 0.376 | 0.376 | | | |
| Nemotron multi, linear + io layers | nemotron | 1 | 0.379 | 0.357 | 0.386 | 0.364 | +0.010 | −0.012 | 0.603 |
| Qwen3 single | qwen3 | 1 | 0.373 | 0.373 | 0.355 | 0.355 | | | |
| Qwen3 multi, linear + io layers | qwen3 | 1 | 0.388 | 0.371 | 0.371 | 0.354 | +0.016 | −0.001 | 0.671 |
| AMER repro Llama-3.2-1B single | inf | 3 | 0.215 ± 0.001 | 0.215 ± 0.001 | 0.221 ± 0.001 | 0.221 ± 0.001 | | | |
| AMER repro Llama-3.2-1B multi | inf | 3 | 0.226 ± 0.001 | 0.216 ± 0.002 | 0.228 ± 0.001 | 0.218 ± 0.001 | +0.008 ± 0.002 | −0.003 ± 0.002 | 0.749 ± 0.009 |
| AMER repro Llama-3.2-3B single | inf | 3 | 0.216 ± 0.002 | 0.216 ± 0.002 | 0.218 ± 0.004 | 0.218 ± 0.004 | | | |
| AMER repro Llama-3.2-3B multi | inf | 3 | 0.232 ± 0.002 | 0.222 ± 0.002 | 0.231 ± 0.001 | 0.221 ± 0.001 | +0.012 ± 0.003 | +0.002 ± 0.003 | 0.746 ± 0.016 |
| AMER repro Qwen3-4B single | inf | 3 | 0.219 ± 0.001 | 0.219 ± 0.001 | 0.224 ± 0.001 | 0.224 ± 0.001 | | | |
| AMER repro Qwen3-4B multi | inf | 3 | 0.229 ± 0.003 | 0.219 ± 0.002 | 0.233 ± 0.003 | 0.223 ± 0.002 | +0.008 ± 0.003 | −0.002 ± 0.003 | 0.758 ± 0.004 |
| AMER repro Llama-3.1-8B single | inf | 3 | 0.227 ± 0.002 | 0.227 ± 0.002 | 0.234 ± 0.002 | 0.234 ± 0.002 | | | |
| AMER repro Llama-3.1-8B multi | inf | 3 | 0.244 ± 0.001 | 0.233 ± 0.002 | 0.248 ± 0.001 | 0.237 ± 0.001 | +0.014 ± 0.003 | +0.003 ± 0.004 | 0.674 ± 0.006 |

(q-random is the same as in the full-test table.)

### What this tells us

1. **Geometrically, our multi vectors behave like AMER's: no worse, slightly better.**
   - With the nearest vector per target, every multi run sits a little closer to its targets than its single run. F gains +0.008 to +0.010 in lift; the repro gains +0.004 to +0.009. On low-sim the gains are larger in both (+0.012 to +0.014 vs +0.008 to +0.014).
   - The diversity of the five vectors is also the same: query pair cos 0.70–0.76 in F vs 0.69–0.77 in the repro.
   - So the difference in outcomes (section 1) is not that AMER's vectors spread out more or reach the targets better.
2. **In neither setup do the vectors specialise to separate targets.**
   - Hungarian lift is at or below the single run in every multi run: F −0.008 to −0.011, repro −0.003 to −0.008, Nemotron −0.021.
   - Forcing a different vector onto each target makes the match worse than giving every target the single query. In practice one vector (vector 1) does most of the work and the others sit nearby, about 0.7–0.77 cosine to each other.
   - This matches section 1, where vectors 2–5 retrieve far worse than vector 1 alone.
3. **The single baselines differ.** F's single is closer to its targets (lift 0.270) than the repro singles (0.250–0.256 for 1B / 3B / Qwen3-4B). Only the 8B repro single comes close (0.266). Again the repro's weaker single queries, not stronger multi vectors, set up the gains.

## 3. rho: is a single vector geometrically unable to cover the golds?

**What it measures.** This is the September analysis (`rho_analysis/REPORT.md`), redone on the current full corpus (25.86M chunks_v5 passages; the September run used the incomplete 21M corpus) and in all three passage spaces. For each question:
- `D` = the largest distance between two of its targets (one passage per gold cluster, the dataset's top-scored one).
- `r_100(x)` = the distance from a point x to its 100th-nearest passage in the whole corpus. Distances are Euclidean on unit vectors: d = √(2 − 2·cos).
- **rho = D / r_100.**
  - A ball that holds all targets needs radius ≥ D/2. So **rho > 2 proves** that no single query vector can have all targets in its top 100.
  - **rho < √2** means one vector can, in principle.
  - In between depends on the configuration.

Two versions:
- **rho_oracle:** x = the normalised centroid of the targets, the best plausible single query. It depends only on the data and the passage space, not on any model. Its r_100 comes from an exact search of the full corpus.
- **rho_query:** x = the trained single run's own query vector. Its exact top-100 matches the run's saved retrieval list at 99.6–99.98% overlap.

### rho_oracle, per passage space

| Space | k | median rho | rho ≥ √2 | rho > 2 | low-sim: rho ≥ √2 | other questions: rho ≥ √2 | median target pair cos |
|---|---|---|---|---|---|---|---|
| INF | 5 | 1.67 | 99.6% | 2.8% | 100.0% | 99.4% | 0.850 |
| INF | 20 | 1.51 | 79.8% | 0.2% | 94.4% | 72.6% | 0.850 |
| INF | **100** | **1.41** | **49.2%** | **0.0%** | 78.5% | 34.5% | 0.850 |
| Nemotron | 100 | 1.24 | 3.0% | 0.0% | 1.7% | 3.7% | 0.392 |
| Qwen3 | 100 | 1.34 | 22.0% | 0.0% | 33.9% | 16.1% | 0.516 |

(Nemotron / Qwen3 at k = 5: 94.9% / 99.6% ≥ √2; at k = 20: 17.7% / 58.9%.)

### rho_query, k = 100

| Single run | Space | n | median rho_query | rho ≥ √2 | median r_100, query | median r_100, centroid |
|---|---|---|---|---|---|---|
| F single | INF | 3 | 0.49 | 0% | 1.226 (cos 0.25) | 0.435 (cos 0.91) |
| AMER repro singles (all 4 LMs) | INF | 12 | 0.50 | 0% | 1.217–1.224 | 0.435 |
| Nemotron single | Nemotron | 1 | 1.07 | 0% | 1.119 | 0.964 |
| Qwen3 single | Qwen3 | 1 | 1.01 | 0% | 1.076 | 0.812 |

### Does rho predict where multi beats single?

Per question, multi either wins (covers all golds, single does not), loses, or ties. **AUC** = the probability that a random win question has higher rho than a random loss question. 0.5 means no signal. The two gap columns are multi − single MRecall@100 within each rho_oracle regime (INF: 261 questions ≥ √2, 270 below).

| Multi run | n | Wins / losses | AUC rho_oracle | AUC rho_query | AUC diameter D | AUC low-sim flag | Gap, rho_oracle < √2 | Gap, rho_oracle ≥ √2 |
|---|---|---|---|---|---|---|---|---|
| F multi, linear | 3 | 11 / 21 | 0.65 ± 0.08 | 0.59 ± 0.08 | 0.62 ± 0.07 | 0.56 ± 0.03 | **−4.3 ± 0.8** | +0.8 ± 1.0 |
| F multi, cap | 3 | 10 / 25 | 0.62 ± 0.10 | 0.59 ± 0.11 | 0.58 ± 0.09 | 0.57 ± 0.11 | **−5.6 ± 2.4** | −0.1 ± 2.1 |
| F multi, linear + io layers | 3 | 9 / 22 | 0.62 ± 0.09 | 0.60 ± 0.13 | 0.62 ± 0.11 | 0.57 ± 0.02 | **−4.3 ± 2.5** | −0.4 ± 0.4 |
| Nemotron multi, linear + io layers | 1 | 16 / 35 | 0.49 | 0.45 | 0.47 | 0.53 | −3.7 | +0.0 (16 q) |
| Qwen3 multi, linear + io layers | 1 | 5 / 25 | 0.46 | 0.53 | 0.57 | 0.48 | −4.6 | −0.9 (117 q) |
| AMER repro Llama-3.2-1B | 3 | 31 / 12 | 0.77 ± 0.02 | 0.80 ± 0.03 | 0.79 ± 0.05 | 0.72 ± 0.11 | +2.1 ± 4.4 | **+5.0 ± 0.7** |
| AMER repro Llama-3.2-3B | 3 | 22 / 21 | 0.58 ± 0.05 | 0.61 ± 0.04 | 0.60 ± 0.05 | 0.60 ± 0.01 | +0.0 ± 0.4 | +0.4 ± 1.4 |
| AMER repro Qwen3-4B | 3 | 32 / 13 | 0.63 ± 0.05 | 0.69 ± 0.04 | 0.66 ± 0.03 | 0.56 ± 0.05 | +3.2 ± 1.5 | **+4.0 ± 0.8** |
| AMER repro Llama-3.1-8B | 3 | 27 / 20 | 0.56 ± 0.05 | 0.58 ± 0.02 | 0.57 ± 0.05 | 0.53 ± 0.07 | +1.7 ± 3.1 | +0.9 ± 1.2 |

### What this tells us

1. **The September conclusion holds on the full corpus.**
   - In the INF space, half the QAMPARI test questions (49%; September: 53%) have targets too spread out for the best single point to comfortably hold them in a top 100.
   - None are provably out of reach (rho > 2: 0%; September: 0.75%).
   - Low-sim is strongly enriched for these questions (78.5% vs 34.5%), as its definition implies.
   - The share depends strongly on k: 99.6% at k = 5, 80% at k = 20.
2. **The passage space matters a lot.** The same questions have rho ≥ √2 for only 3% in the Nemotron space and 22% in the Qwen3 space. Their targets are less similar to each other (cos 0.39 / 0.52 vs 0.85 in INF). But passages there are also more spread out around the centroid, so the top-100 ball is larger relative to D. *In those spaces a single vector is geometrically sufficient for almost every question.* That leaves the multi model little to win, which fits their near-0.5 AUCs.
3. **Trained single queries are far from every passage.**
   - The trained query's 100th neighbour sits at cosine ≈ 0.25 (r = 1.22). The centroid's sits at 0.91 (r = 0.44). Hence rho_query ≈ 0.5 for every run.
   - The targets' cosine to that same query is also ≈ 0.25 (section 2). So each gold sits right at the edge of the query's top-100 ball, and whether it makes the cut comes down to small score differences.
   - rho_query therefore says nothing about geometric infeasibility for trained queries, only how questions rank.
4. **Where multi gains, it gains on high-rho questions, in AMER and in F alike.**
   - rho_oracle separates wins from losses in both setups: AUC 0.62–0.65 for F, 0.56–0.77 for the repro.
   - The difference is on the *low-rho* half, the questions one vector can handle. There F's multi runs lose 4–6 points: the merge displaces passages from a strong vector-1 list (section 1).
   - The repro does not lose there (+0.0 to +3.2): its first vector beats its weak single run everywhere.
   - On the high-rho half, F breaks even (−0.4 to +0.8). The repro gains +4 to +5 for 1B / Qwen3-4B, but part of that is the same first-vector effect.

## Summary: why AMER gains and our runs don't (QAMPARI)

- **Most of AMER's gain is a weak-baseline effect.**
  - The repro single runs score below untrained INF-Retriever (13.9–24.0 vs 24.48).
  - The multi model's first vector alone already beats them by +1.9 (1B) and +3.6 (Qwen3-4B) on the full test, and by about +5 on low-sim.
  - F's singles get a matched second update per step, are strong (35.1), and the first vector only ties them.
- **The extra vectors look the same in both setups.** They are no more diverse in AMER (pair cos ≈ 0.7–0.77 in both). They don't specialise to separate targets in either (Hungarian ≤ single). In both, they help most on questions whose golds are geometrically spread out (rho AUC > 0.5).
- **Merging is what turns this into a net loss for F.** About half of QAMPARI questions are coverable by one vector (rho_oracle < √2). On those, adding vectors 2–5 to RRF pushes out golds from F's strong vector-1 list: −4 to −6 points. On the spread-out half, F's gains only offset the merge cost.
- **Nemotron and Qwen3 spaces leave less to win.** Only 3% / 22% of questions are geometrically hard there, against 49% in the INF space.
- **Implication.** To show a real multi-query gain over a strong single baseline, the extra vectors need to be good enough on their own to be worth the top-100 slots they take. Alternatively, merging should only pull from vectors 2–5 on questions likely to need them. The "best vector" (≈ +3) and "union" (≈ +7) columns of section 1 bound what is available.

## 4. AmbigQA

**Runs.** k = 2 query vectors, all in the frozen INF space:
- *F recipe (AmbigQA)* = `lambig_{single,multi}_s{0,1,2}`. These are F's QAMPARI recipe (causal, input/output layers, one-label update, ramp→1) trained on AmbigQA, selected on dev MRecall (ladder session).
- *AMER repro* = `{lm}_{single, multi_SS}` × seeds 0–2.

Untrained INF-Retriever scores 77.39 / 67.64 (all / low-sim) and beats every trained run here.

**How AmbigQA differs.**
- *Gold matching:* golds have no corpus ids. A question is covered when each answer string appears in some top-100 passage (the paper's `has_answer`). All 30 runs reproduce the registry exactly with this scorer.
- *Targets for sections 2–3:* the per-answer evidence passages (`positive_ctxs`, 26,423 passages). They come from a different Wikipedia dump, so they are not corpus passages. I embedded them with base INF-Retriever, using the same procedure as the corpus; it reproduces stored corpus vectors at cosine 1.00000.
- *Representative:* each answer's first evidence passage stands for it in D and the centroid. Its similarity to a query is the max over its evidence passages.
- *Low-sim:* the paper's 275 questions.

### Per-vector MRecall@100

| Multi run | n | Single | Vec 1 | Vec 2 | Merged (RRF) | First-vector effect | Merge effect | Gap | Best vector | Union of 2 | Wins / losses |
|---|---|---|---|---|---|---|---|---|---|---|---|
| *Full test (827 q)* | | | | | | | | | | | |
| F recipe (AmbigQA) | 3 | 73.6 ± 0.2 | 74.0 ± 0.5 | 69.6 ± 0.9 | 73.7 ± 0.3 | +0.3 ± 0.3 | −0.2 ± 0.7 | +0.1 ± 0.5 | 76.7 ± 0.2 | 76.9 ± 0.3 | 17 / 16 |
| AMER repro Llama-3.2-1B | 3 | 60.2 ± 0.2 | 64.1 ± 0.7 | 62.6 ± 0.3 | 64.1 ± 0.3 | **+3.9 ± 0.7** | +0.0 ± 0.5 | +3.9 ± 0.5 | 66.3 ± 0.4 | 66.3 ± 0.5 | 50 / 18 |
| AMER repro Llama-3.2-3B | 3 | 65.8 ± 0.5 | 67.6 ± 0.3 | 67.0 ± 0.2 | 67.7 ± 0.2 | **+1.8 ± 0.7** | +0.0 ± 0.3 | +1.9 ± 0.4 | 69.6 ± 0.6 | 69.6 ± 0.5 | 39 / 24 |
| AMER repro Qwen3-4B | 3 | 63.4 ± 0.6 | 66.0 ± 0.3 | 64.4 ± 1.1 | 65.7 ± 0.5 | **+2.6 ± 0.4** | −0.2 ± 0.2 | +2.4 ± 0.6 | 67.9 ± 0.2 | 67.9 ± 0.1 | 43 / 24 |
| AMER repro Llama-3.1-8B | 3 | 66.1 ± 1.7 | 69.6 ± 0.1 | 68.3 ± 0.8 | 69.7 ± 0.3 | **+3.4 ± 1.6** | +0.1 ± 0.3 | +3.5 ± 1.9 | 71.6 ± 0.4 | 71.7 ± 0.4 | 50 / 21 |
| *Low-sim (275 q)* | | | | | | | | | | | |
| F recipe (AmbigQA) | 3 | 63.5 ± 0.2 | 65.5 ± 0.4 | 58.1 ± 1.5 | 63.8 ± 1.4 | +1.9 ± 0.6 | −1.7 ± 1.4 | +0.2 ± 1.5 | 68.1 ± 0.6 | 68.4 ± 0.4 | 9 / 8 |
| AMER repro Llama-3.2-1B | 3 | 47.9 ± 1.4 | 51.8 ± 0.2 | 50.1 ± 0.8 | 51.9 ± 1.4 | **+3.9 ± 1.5** | +0.1 ± 1.2 | +4.0 ± 2.4 | 53.8 ± 1.0 | 53.8 ± 1.0 | 16 / 5 |
| AMER repro Llama-3.2-3B | 3 | 50.3 ± 0.6 | 53.7 ± 0.8 | 52.4 ± 0.6 | 53.3 ± 0.6 | **+3.4 ± 0.9** | −0.4 ± 0.4 | +3.0 ± 0.6 | 55.6 ± 1.0 | 55.9 ± 0.8 | 16 / 7 |
| AMER repro Qwen3-4B | 3 | 50.1 ± 1.4 | 52.0 ± 1.3 | 50.5 ± 0.4 | 51.8 ± 0.6 | **+1.9 ± 0.8** | −0.2 ± 0.8 | +1.7 ± 0.8 | 54.3 ± 0.6 | 54.4 ± 0.4 | 14 / 10 |
| AMER repro Llama-3.1-8B | 3 | 50.9 ± 2.5 | 55.9 ± 1.2 | 55.0 ± 0.8 | 56.2 ± 1.0 | **+5.0 ± 3.7** | +0.4 ± 1.0 | +5.3 ± 3.1 | 58.1 ± 0.8 | 58.2 ± 0.7 | 21 / 6 |

### Query–target similarity (full test; low-sim in `results/highlights/ambig_tables.md`, same pattern)

| Run | n | q-random | Closest | Hungarian | Lift closest | Lift Hungarian | Multi − single, closest lift | Multi − single, Hungarian lift | Query pair cos |
|---|---|---|---|---|---|---|---|---|---|
| F recipe (AmbigQA) single | 3 | 0.010 ± 0.002 | 0.298 ± 0.003 | 0.298 ± 0.003 | 0.288 ± 0.003 | 0.288 ± 0.003 | | | |
| F recipe (AmbigQA) multi | 3 | 0.008 ± 0.004 | 0.301 ± 0.007 | 0.289 ± 0.009 | 0.293 ± 0.003 | 0.280 ± 0.005 | +0.005 ± 0.005 | −0.008 ± 0.008 | 0.842 ± 0.033 |
| AMER repro Llama-3.2-1B single | 3 | 0.010 ± 0.002 | 0.271 ± 0.002 | 0.271 ± 0.002 | 0.260 ± 0.001 | 0.260 ± 0.001 | | | |
| AMER repro Llama-3.2-1B multi | 3 | 0.015 ± 0.001 | 0.286 ± 0.003 | 0.282 ± 0.003 | 0.271 ± 0.002 | 0.267 ± 0.002 | +0.010 ± 0.002 | +0.006 ± 0.002 | 0.911 ± 0.004 |
| AMER repro Llama-3.2-3B single | 3 | 0.014 ± 0.000 | 0.279 ± 0.002 | 0.279 ± 0.002 | 0.266 ± 0.003 | 0.266 ± 0.003 | | | |
| AMER repro Llama-3.2-3B multi | 3 | 0.016 ± 0.001 | 0.294 ± 0.001 | 0.291 ± 0.001 | 0.278 ± 0.001 | 0.275 ± 0.001 | +0.012 ± 0.002 | +0.009 ± 0.002 | 0.944 ± 0.004 |
| AMER repro Qwen3-4B single | 3 | 0.016 ± 0.001 | 0.282 ± 0.003 | 0.282 ± 0.003 | 0.266 ± 0.002 | 0.266 ± 0.002 | | | |
| AMER repro Qwen3-4B multi | 3 | 0.019 ± 0.004 | 0.293 ± 0.003 | 0.290 ± 0.003 | 0.273 ± 0.000 | 0.270 ± 0.000 | +0.007 ± 0.002 | +0.004 ± 0.002 | 0.957 ± 0.007 |
| AMER repro Llama-3.1-8B single | 3 | 0.013 ± 0.004 | 0.277 ± 0.008 | 0.277 ± 0.008 | 0.264 ± 0.005 | 0.264 ± 0.005 | | | |
| AMER repro Llama-3.1-8B multi | 3 | 0.015 ± 0.003 | 0.296 ± 0.004 | 0.291 ± 0.005 | 0.280 ± 0.002 | 0.276 ± 0.003 | +0.016 ± 0.004 | +0.012 ± 0.005 | 0.895 ± 0.016 |

### rho

| | k = 5 | k = 20 | k = 100 |
|---|---|---|---|
| rho_oracle ≥ √2, all questions | 42.4% | 18.6% | **5.4%** |
| rho_oracle ≥ √2, low-sim / other questions | 63.6% / 31.9% | 30.9% / 12.5% | 12.0% / 2.2% |
| rho_oracle > 2 | 0.2% | 0% | 0% |

Median rho_oracle at k = 100 is 1.12, and the median target pair cosine is 0.891. In September, with baseline-found golds on the old corpus, 1.1% were ≥ √2. rho_query ≈ 0.41 for every single run (r_100 ≈ 1.22, the same off-manifold placement as on QAMPARI).

| Multi run | n | AUC rho_oracle | AUC rho_query | AUC diameter | AUC low-sim flag | Gap, rho_oracle < √2 (782 q) | Gap, rho_oracle ≥ √2 (45 q) |
|---|---|---|---|---|---|---|---|
| F recipe (AmbigQA) | 3 | 0.47 ± 0.05 | 0.46 ± 0.07 | 0.48 ± 0.08 | 0.52 ± 0.06 | +0.1 ± 0.7 | +0.0 ± 3.8 |
| AMER repro Llama-3.2-1B | 3 | 0.52 ± 0.13 | 0.53 ± 0.13 | 0.54 ± 0.13 | 0.53 ± 0.08 | **+4.1 ± 0.6** | +0.7 ± 3.4 |
| AMER repro Llama-3.2-3B | 3 | 0.46 ± 0.05 | 0.44 ± 0.05 | 0.45 ± 0.07 | 0.55 ± 0.03 | **+1.9 ± 0.4** | +1.5 ± 1.3 |
| AMER repro Qwen3-4B | 3 | 0.40 ± 0.05 | 0.42 ± 0.06 | 0.44 ± 0.06 | 0.46 ± 0.03 | **+2.4 ± 0.7** | +2.2 ± 3.8 |
| AMER repro Llama-3.1-8B | 3 | 0.37 ± 0.02 | 0.41 ± 0.06 | 0.44 ± 0.07 | 0.56 ± 0.07 | **+3.7 ± 2.2** | +1.5 ± 3.4 |

### What this tells us

1. **On AmbigQA, the AMER gain is entirely the first vector.**
   - The merge effect is 0 ± 0.5 for every repro LM. Vector 1 alone beats the repro single by +1.8 to +3.9 (low-sim +1.9 to +5.0), which equals the headline gap.
   - Vector 2 retrieves almost as well as vector 1 (e.g. 62.6 vs 64.1), because the two vectors are near-copies: pair cosine 0.89–0.96.
   - That is also why the repro's Hungarian lift is *above* its single run, unlike on QAMPARI: both vectors are simply a better-placed single query.
2. **The gain has nothing to do with geometry.** Only 5% of AmbigQA questions have spread-out golds (rho_oracle ≥ √2). rho does not predict wins (AUC 0.37–0.54; for 8B and Qwen3-4B, wins are, if anything, on *lower*-rho questions). The repro gains on the 782 easy questions about as much as on the 45 hard ones.
3. **F's AmbigQA runs: no first-vector advantage and no merge benefit (+0.1).** F's single is again much stronger than the repro's: 73.6 vs 60–66, and query–target lift 0.288 vs 0.260–0.266. Every trained run, F's included, stays below untrained INF-Retriever (77.4).

## Overall

The two datasets agree:
- **The AMER reproduction's multi-vs-single gains come mainly from its multi model's first vector being a better single query than its weak single baseline.** That accounts for nearly all of the gain on AmbigQA and most of it on QAMPARI.
- **The additional vectors contribute only on QAMPARI.** There they help on the geometrically spread-out half of the questions, in AMER and in our runs alike.
- **With a strong, compute-matched single baseline (F),** that help is cancelled on QAMPARI by what the merge displaces on the easy half. On AmbigQA there is nothing for the extra vector to do: only 5% of questions are geometrically hard.

**Open check.** Testing "the repro's first-vector advantage comes from the extra one-label update" needs a repro single run with a matched second update per step. That would be a new training run; not started.
