"""Highlight runs for the 2026-11-23 analyses (per-vector MRecall, query-target similarity, rho).

Each run: name, group (table group), space (frozen passage space its queries live in), mode, seed, pair (the single run a
multi run is compared with, same seed), and where its query vectors / retrieved lists are:
  - phaseC runs (F / N): `dir` = results/phaseC/full/qampari/<run>_s<step> (test_qemb.npy, test_steps.jsonl, test/qampari.jsonl)
  - AMER repro runs: `qemb` (.npy; multi stored as (531*5, 1536)) and `pkl` = top500_full.pkl, key = run key
Selected checkpoints come from reports/all_runs/registry.csv (score_dir).
"""
import csv
import os

REG = "reports/all_runs/registry.csv"
TEST = "data/amer_data/eval_data/qampari.jsonl"
LOWSIM = "data/qampari/test531_lowsim_indices_paper.txt"
SPACES = {
    "inf": "wikipedia_embeddings/qampari/shared_frozen_base_512/passages_*",
    "nemotron": "wikipedia_embeddings/qampari/nemotron_frozen_base_512/passages_*",
    "qwen3": "wikipedia_embeddings/qampari/qwen3emb06_frozen_base_512/passages_*",
}
OUT = "results/highlights"

F = "clean_v3_f_qampari_"
F_FAMS = [  # (group label, run base, mode)
    ("F single", "S0_single_10k_2step_causal", "single"),
    ("F multi, linear", "S0_10k_onelabel_causal", "multi"),
    ("F multi, cap", "S0_cap10k_onelabel_causal", "multi"),
    ("F multi, linear + io layers", "S0_10k_onelabel_causal_ioproj", "multi"),
]
N = "clean_v3_n_qampari_"
N_RUNS = [  # (group, run id, mode, space, pair)
    ("Nemotron single", N + "nemo_S0_single_10k_2step", "single", "nemotron", None),
    ("Nemotron multi, linear + io layers", N + "nemo_S0_10k_onelabel_ioproj", "multi", "nemotron",
     N + "nemo_S0_single_10k_2step"),
    ("Qwen3 single", N + "qw3_S0_single_10k_2step_1gpu", "single", "qwen3", None),
    ("Qwen3 multi, linear + io layers", N + "qw3_S0_10k_onelabel_ioproj", "multi", "qwen3",
     N + "qw3_S0_single_10k_2step_1gpu"),
]
REPRO_LMS = [("llama-1b", "Llama-3.2-1B"), ("llama-3b", "Llama-3.2-3B"), ("qwen3-4b", "Qwen3-4B"), ("llama-8b", "Llama-3.1-8B")]


def _reg():
    return {r["run_id"]: r for r in csv.DictReader(open(REG))}


def runs():
    reg = _reg()
    out = []

    def phasec(rid):
        r = reg[rid]
        d = r["score_dir"].split(" ")[0]
        assert os.path.isdir(d), d
        return d, r

    for grp, base, mode in F_FAMS:
        for seed, suf in ((0, ""), (1, "_rseed1"), (2, "_rseed2")):
            rid = F + base + suf
            d, r = phasec(rid)
            pair = None if mode == "single" else F + "S0_single_10k_2step_causal" + suf
            out.append(dict(name=rid, group=grp, space="inf", mode=mode, seed=seed, pair=pair, dir=d,
                            sel=r["sel"], reg_all=r["test_all"], reg_low=r["test_lowsim"]))
    for grp, rid, mode, space, pair in N_RUNS:
        d, r = phasec(rid)
        out.append(dict(name=rid, group=grp, space=space, mode=mode, seed=0, pair=pair, dir=d,
                        sel=r["sel"], reg_all=r["test_all"], reg_low=r["test_lowsim"]))
    for lm, pretty in REPRO_LMS:
        base = f"paper_repro_data/eval/{lm}/qampari"
        for seed in (0, 1, 2):
            for mode, key in (("single", f"{lm}_single_{seed}"), ("multi", f"{lm}_multi_SS_srm10_{seed}")):
                rid = f"repro_qampari_{key}"
                r = reg.get(rid, {})
                out.append(dict(name=rid, group=f"AMER repro {pretty} {'single' if mode == 'single' else 'multi (AMER)'}",
                                space="inf", mode=mode, seed=seed,
                                pair=None if mode == "single" else f"repro_qampari_{lm}_single_{seed}",
                                qemb=f"{base}/qemb/{key}.npy", pkl=f"{base}/top500_full.pkl", key=key,
                                sel=r.get("sel", ""), reg_all=r.get("test_all", ""), reg_low=r.get("test_lowsim", "")))
    names = {r["name"] for r in out}
    assert all(r["pair"] in names for r in out if r["pair"]), "missing pair"
    return out


if __name__ == "__main__":
    for r in runs():
        print(r["name"], r["group"], r["space"], r["mode"], r["seed"], r.get("dir") or r["qemb"], r["sel"], r["reg_all"],
              r["reg_low"])


# ---------------------------------------------------------------- AmbigQA (k = 2; all runs in the frozen INF space)
AMBIG_GOLD = "data/ambiguous/qampari_embeddings_data/ambignq+nqopen-all_multi_answer_evidence_dev_2_to_5_ctxs.jsonl"
AMBIG_LOWSIM = "data/ambiguous/qampari_embeddings_data/large_distance_indices_inf.txt"


def ambig_runs():
    reg = _reg()
    out = []
    for seed in (0, 1, 2):  # F recipe on AmbigQA (ladder session): causal + ioproj, onelabel, ramp->1
        for mode in ("single", "multi"):
            rid = f"lambig_{mode}_s{seed}"
            r = reg[rid]
            step = r["sel"].split("@")[1]
            key = f"{rid}__step-{step}"
            out.append(dict(name=rid, group=f"F recipe (AmbigQA) {mode}", space="inf", mode=mode, seed=seed,
                            pair=None if mode == "single" else f"lambig_single_s{seed}",
                            qemb=f"results/ladder/{rid}/test/qv/{key}.npy", pkl=f"results/ladder/{rid}/test/top500.pkl",
                            key=key, sel=r["sel"], reg_all=r["test_all"], reg_low=r["test_lowsim"]))
    for lm, pretty in REPRO_LMS:
        base = f"paper_repro_data/eval/{lm}/ambiguous_qe"
        for seed in (0, 1, 2):
            for mode, key in (("single", f"{lm}_single_{seed}"), ("multi", f"{lm}_multi_SS_{seed}")):
                rid = f"repro_ambigqa_{key}"
                r = reg[rid]
                out.append(dict(name=rid, group=f"AMER repro {pretty} {'single' if mode == 'single' else 'multi (AMER)'}",
                                space="inf", mode=mode, seed=seed,
                                pair=None if mode == "single" else f"repro_ambigqa_{lm}_single_{seed}",
                                qemb=f"{base}/qemb/{key}.npy", pkl=f"{base}/top500_full.pkl", key=key,
                                sel=r["sel"], reg_all=r["test_all"], reg_low=r["test_lowsim"]))
    return out
