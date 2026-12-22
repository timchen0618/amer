# Storage log

Checkpoints deleted or pruned, and archive usage at the time. Add new entries at the end.
What was moved to `/archive`, and how to copy it back, is in the Storage section of `CLAUDE.md`.
For current usage, run `myquota`.

## 2026-11-26

- **Archive usage after the moves** (`myquota`, not re-measured by `find`): ~1.81 TB and ~16.6k of 20,000 files, i.e. ~3.4k file slots left.
- **Deleted 2026-11-26 (not archived):** all `*olshuf*` checkpoints (8 runs: `clean_v3_n_qampari_S0_{10k_onelabel,cap10k_onelabel,cap10k_onelabel_causal_v2,cap10k_onelabel_causal_rseed1,single_10k_2step,single_10k_2step_causal_v2}_olshuf*` on /scratch and `qw3_S0_cap10k_onelabel_olshuf_v2`, `qw3_S0_single_10k_2step_1gpu_olshuf` after they had been archived; ~56G; their scores remain in the registry) and three `ladder_d_*.dead_11261017` folders (42G). Other deleted checkpoints: the `f_qampari_C_*` objective-audit runs and most J runs, deleted in earlier cleanups, so they cannot be re-evaluated.
- **Pruned 2026-11-26 (A2a AmbigQA frozen-INF, user-approved):** in `checkpoints/ambigqa/lambig_multi_s{0,1,2}` only the registry-selected step is kept (`step-1500`, `step-1800`, `step-1200`); the other step of each (`step-1200`, `step-600`, `step-1500`; 3 x 6.7G) was deleted. The three `lambig_single_s*` runs already held only their selected step.
