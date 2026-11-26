"""Build the all-runs registry + report from the three catalogs and the central low-sim rescore (2026-11-22).

Inputs (reports/all_runs/): catalog_{A,B,C}.csv (see SPEC.md), rescore_qampari.csv (rescore_lowsim.py).
Outputs: registry.csv (one row per run and seed, plus mean rows), registry.json (for the HTML page),
         ../all_runs_2026-11-22.md (tables).
Stdlib only.
"""
import csv, json, os, re, statistics as st
from collections import OrderedDict, defaultdict

D = "reports/all_runs"
OUT_MD = "reports/all_runs_2026-11-22.md"


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- load
cat = []
for L in "ABC":
    for r in csv.DictReader(open(f"{D}/catalog_{L}.csv")):
        r["_cat"] = L
        cat.append(r)

resc = {}
for r in csv.DictReader(open(f"{D}/rescore_qampari.csv")):
    resc[(r["dir"], r["agg"])] = r

# reference rows: excluded-by-date singles that serve as counterparts, and untrained bases of other retrievers
REF = [
    dict(run_id="clean_v3_abl2_qampari_C_single", section="QAMPARI", category="2a_inf", query_model="INF-1.5B", mode="S",
         k="1", schedule="-", steps="2500", tuning="FullFT", lr="1e-5", temp="0.05", extras="", data="clean_v3_hn", seed="0",
         status="ref", sel_rule="DR", sel_step="500", agg="-", test_all="31.26", dev="31.8",
         score_dir="results/phaseC/full/qampari/clean_v3_abl2_qampari_C_single_s500",
         source="results/phaseC/fullq_qampari_clean_v3_abl2_frozen_fa.driver.out",
         notes="Launched 2026-10-08 (before the 10-13 cutoff); listed only as the single counterpart of the C_* audit runs. 2500 steps, t 0.05, bidirectional, no io layers, dev = cleanv2 dev500."),
    dict(run_id="clean_v3_abl_qampari_single", section="QAMPARI", category="3_joint", query_model="INF-1.5B", mode="S",
         k="1", schedule="-", steps="2500", tuning="FullFT", lr="1e-5", temp="0.05", extras="", data="clean_v3_hn", seed="0",
         status="ref", sel_rule="DR", sel_step="2000", agg="-", test_all="53.30", dev="64.80",
         score_dir="results/phaseC/full/qampari/clean_v3_abl_qampari_single_s2000",
         source="reports/joint_doc_encoder_runs_2026-11-20.md",
         notes="Joint round 1 (before the 10-13 cutoff); listed only as the closest single counterpart of the J runs. Same recipe as J (2500 steps, clean_v3_hn, bidirectional)."),
    dict(run_id="base_nemotron_qampari", section="QAMPARI", category="2b_nemotron", query_model="Nemotron", mode="base",
         k="1", schedule="-", status="ref", sel_rule="-", test_all="18.64", dev="11.79",
         source="reports/objective_audit_2026-10-13/N_nemotron_final_report_2026-11-15.md (row 2)",
         notes="Untrained Nemotron query + doc encoder; low-sim not recorded."),
    dict(run_id="base_qwen3_qampari", section="QAMPARI", category="2c_qwen3", query_model="Qwen3-Emb", mode="base",
         k="1", schedule="-", status="ref", sel_rule="-", test_all="6.40", dev="8.13", test_large3="1.19",
         source="results/phaseC/fusion/q_partial.json (base)",
         notes="Untrained Qwen3-Embedding; low-sim not recorded."),
]
for r in REF:
    r["_cat"] = "ref"
cat += REF
SPEC_COLS = list(csv.DictReader(open(f"{D}/catalog_A.csv")).fieldnames)
for r in cat:
    for c in SPEC_COLS:
        if r.get(c) is None:
            r[c] = ""

# ---------------------------------------------------------------- normalise
PREFIX = ["clean_v3_jf_qampari_", "clean_v3_j_qampari_", "clean_v3_f_qampari_", "clean_v3_n_qampari_", "clean_v3_", "repro_"]


def short(rid):
    for p in PREFIX:
        if rid.startswith(p):
            return rid[len(p):]
    return rid


def schedule(r):
    if r["mode"] != "M":
        return "-"
    s, ex = r["schedule"], r["extras"]
    if s == "SS":
        return "fast→.8" if "srm10" in ex else "ramp→.8"
    if s == "cap":
        return "ramp→.8" if r["_cat"] == "A" else "fast→.8"  # A's cap = P3/ladder (saturate 1.0); B/C cap = cap10k (saturate 0.1)
    if s == "linear":
        for t in ("sat50", "sat75"):
            if t in ex:
                return f"ramp→1@{t[3:]}%"
        return "ramp→1"
    if s == "mult10":
        return "fast→1"
    if s in ("const", "full-samp"):
        return "always"
    return s or "?"


DROP_TAGS = {"srm1", "srm10", "sat50", "sat75", "-", ""}
TAG_ORDER = ["causal", "ioproj", "ioprojrand", "inproj", "mlpin", "outproj", "outprojrand", "onelabel", "olshuf", "2step",
             "seq", "seqused", "masked", "hps0.1", "hps0.25", "hps0.5", "detach", "fednorm", "HN0.5", "noHN", "neg3", "neg15",
             "clip5", "docstop1250", "docstop5000", "paperprompt", "trainmode", "b64", "e188", "1gpu"]


def extras(r):
    tags = [t for t in r["extras"].split("+") if t not in DROP_TAGS]
    if r["_cat"] in ("B", "C", "ref") and r["mode"] in ("M", "S") and "noHN" not in tags:
        tags.append("HN0.5")  # F-stack default: half of the negatives are mined hard negatives
    if r["mode"] == "S":
        tags = ["2step" if t == "onelabel" else t for t in tags]
    tags = sorted(set(tags), key=lambda t: (TAG_ORDER.index(t) if t in TAG_ORDER else 99, t))
    return "+".join(tags)


def kfmt(steps):
    v = f(steps)
    if v is None:
        return ""
    return f"{v/1000:g}k" if v >= 1000 else f"{int(v)}"


def lrfmt(x):
    v = f(x)
    return "" if v is None else f"{v:.0e}".replace("e-0", "e-")


def family(r):
    rid, c = r["run_id"], r["category"]
    if r["mode"] == "base":
        return "0 Untrained base"
    if c == "1_repro":
        return {"Llama-3.2-1B": "1 Llama-3.2-1B", "Llama-3.2-3B": "2 Llama-3.2-3B", "Qwen3-4B": "3 Qwen3-4B"}.get(r["query_model"], "4 " + r["query_model"])
    if c == "2a_inf":
        if rid.startswith(("P1", "P2", "P3", "cal_")):
            return "1 P: paper recipe, INF query encoder"
        if rid.startswith("ladder_"):
            return "2 Ladder: P3 → F, one change per rung"
        if rid.startswith("lambig"):
            return "5 F recipe on AmbigQA"
        if "_C_" in rid or rid.endswith("_C_single"):
            return "3 C: objective-audit diagnostics"
        if rid.startswith("clean_v3_n_"):
            return "6 N: legacy one-label step / LoRA on INF"
        return "4 S0: F recipe and ablations"
    if c in ("2b_nemotron", "2c_qwen3"):
        return "2 LoRA" if r["tuning"] == "LoRA" else "1 Full fine-tune"
    if c == "3_joint":
        if rid.startswith("clean_v3_jf_"):
            return "2 JF: F recipe, joint doc encoder (Nov)"
        return "1 J: objective-audit variants, joint doc encoder (Oct)"
    return "9 other"


def selfmt(r):
    s = r["sel_rule"]
    if s.startswith("DR (500q"):
        s = "DR"
    elif s.startswith("none"):
        s = "none"
    elif s == "F Stage-A choice":
        s = "F-sel"
    elif s == "-":
        return "-"
    return f"{s}@{r['sel_step']}" if r["sel_step"] else s


def seedflag(r):
    rid = r["run_id"]
    if re.search(r"_seed\d", rid) and not re.search(r"_rseed\d", rid):
        return "†"  # flawed early reruns: batch order = seed 0 shifted
    if "olshuf_rseed1" in rid:
        return "‡"  # N weak second seed
    return ""


# ---------------------------------------------------------------- collapse A's RR/RRF pairs
runs = OrderedDict()
pairs = defaultdict(dict)
for r in cat:
    if r["run_id"].startswith("cal_"):
        continue  # re-scorings of base / F's S0_multi / S0_single, not separate runs
    m = re.match(r"(.+)__(RRF?)$", r["run_id"])
    if m:
        pairs[m.group(1)][m.group(2)] = r
        runs.setdefault(m.group(1), None)
    else:
        runs[r["run_id"]] = dict(r, rr_all="", rr_lowsim="", rr_sel="", checks=[])
for base, p in pairs.items():
    main = p.get("RRF") or dict(p["RR"], test_all="", test_lowsim="", test_large3="")
    rr = p.get("RR", {})
    runs[base] = dict(main, run_id=base, agg="RRF", rr_all=rr.get("test_all", ""), rr_lowsim=rr.get("test_lowsim", ""),
                      rr_sel=rr.get("sel_step", ""), checks=[])
    if rr and rr.get("sel_step") != main.get("sel_step"):
        runs[base]["checks"].append(f"RR row selected at step {rr.get('sel_step')} (RRF at {main.get('sel_step')})")

# ---------------------------------------------------------------- join rescore
for e in runs.values():
    e.setdefault("checks", [])
    sd = os.path.basename(e.get("score_dir", "").split(" ")[0].rstrip("/"))
    if not sd or e["section"] != "QAMPARI":
        continue
    if e["mode"] == "M":
        rrf = resc.get((sd, "rrf"))
        rr = resc.get((sd, "rr"))
        fused = resc.get((sd, "single_or_fused"))
        if rrf:
            if f(e["test_all"]) is not None and abs(f(e["test_all"]) - f(rrf["test_all"])) > 0.02:
                e["checks"].append(f"rescore RRF all {rrf['test_all']} != catalog {e['test_all']}")
            if not e["test_lowsim"]:
                e["test_lowsim"] = rrf["test_lowsim"]
            elif abs(f(e["test_lowsim"]) - f(rrf["test_lowsim"])) > 0.02:
                e["checks"].append(f"rescore RRF lowsim {rrf['test_lowsim']} != catalog {e['test_lowsim']}")
            if not e.get("test_large3"):
                e["test_large3"] = rrf["test_large3"]
        if rr and not e["rr_all"]:
            e["rr_all"], e["rr_lowsim"] = rr["test_all"], rr["test_lowsim"]
        elif rr and not e["rr_lowsim"]:
            e["rr_lowsim"] = rr["test_lowsim"]
        if fused and not rrf and not e["rr_all"]:  # C_* dirs only keep the round-robin fused list
            e["rr_all"], e["rr_lowsim"] = fused["test_all"], fused["test_lowsim"]
            e["checks"].append("per-step lists deleted: only the round-robin list survives, so RRF low-sim cannot be computed")
    else:
        s = resc.get((sd, "single_or_fused")) or resc.get((sd, "single"))
        if s:
            if f(e["test_all"]) is not None and abs(f(e["test_all"]) - f(s["test_all"])) > 0.02:
                e["checks"].append(f"rescore all {s['test_all']} != catalog {e['test_all']}")
            if not e["test_lowsim"]:
                e["test_lowsim"] = s["test_lowsim"]
            if not e.get("test_large3"):
                e["test_large3"] = s["test_large3"]

# ---------------------------------------------------------------- derived columns + gaps
for e in runs.values():
    for col in ("test_all", "test_lowsim", "test_large3", "dev", "rr_all", "rr_lowsim"):
        if f(e.get(col)) is not None:
            e[col] = f"{f(e[col]):.2f}"
    for col in ("query_cos", "target_doc_cos"):
        if f(e.get(col)) is not None:
            e[col] = f"{f(e[col]):.3f}"
    e["name"] = short(e["run_id"])
    e["sched"] = schedule(e)
    e["xtags"] = extras(e)
    e["train"] = " ".join(x for x in (e.get("tuning", ""), lrfmt(e.get("lr")), ("τ" + e["temp"]) if e.get("temp") else "", kfmt(e.get("steps"))) if x)
    e["sel"] = selfmt(e)
    e["fam"] = family(e)
    e["seedf"] = (e.get("seed", "") or "") + seedflag(e)
    e["modek"] = {"M": f"M{e['k']}", "S": "S", "base": "base"}.get(e["mode"], e["mode"])
    e["cp"] = ""
    e["gap_all"] = e["gap_low"] = ""
    if e["mode"] == "M" and e.get("single_counterpart"):
        cp = re.sub(r"__RRF?$", "", e["single_counterpart"])
        e["cp"] = short(cp)
        s = runs.get(cp)
        if s:
            for col, key in (("gap_all", "test_all"), ("gap_low", "test_lowsim")):
                a, b = f(e[key]), f(s[key])
                if a is not None and b is not None:
                    e[col] = f"{a - b:+.2f}"
        else:
            e["checks"].append(f"counterpart {cp} not found")

# ---------------------------------------------------------------- mean rows over seeds
GKEY = ("section", "category", "query_model", "fam", "modek", "sched", "train", "xtags", "data", "sel_rule")
groups = defaultdict(list)
for e in runs.values():
    if e["mode"] in ("M", "S") and e["status"] == "done" and e["seedf"] and not e["seedf"][-1:] in "†‡" and f(e["test_all"]) is not None:
        groups[tuple(e.get(k, "") for k in GKEY)].append(e)
means = []
for key, rows in groups.items():
    seeds = {r["seed"] for r in rows}
    if len(rows) < 2 or len(seeds) < len(rows):
        continue
    m = dict(zip(GKEY, key))
    m.update(run_id="MEAN " + " / ".join(r["name"] for r in rows), name=f"mean of {len(rows)} seeds", mean=True,
             seedf=",".join(sorted(seeds)), status="mean", sel=rows[0]["sel"].split("@")[0], members=[r["run_id"] for r in rows],
             cp="", checks=[], k=rows[0]["k"], mode=rows[0]["mode"])
    for col in ("test_all", "test_lowsim", "gap_all", "gap_low", "rr_all", "rr_lowsim", "query_cos", "target_doc_cos"):
        vals = [f(r.get(col)) for r in rows]
        vals = [v for v in vals if v is not None]
        if len(vals) == len(rows):
            mu = st.mean(vals)
            sd = st.stdev(vals)
            fmt = "{:+.2f}" if col.startswith("gap") else ("{:.3f}" if col.endswith("cos") else "{:.2f}")
            m[col] = fmt.format(mu)
            m[col + "_sd"] = f"{sd:.2f}" if not col.endswith("cos") else f"{sd:.3f}"
        else:
            m[col] = ""
    means.append(m)

# ---------------------------------------------------------------- write registry.csv
COLS = ["run_id", "section", "category", "fam", "query_model", "modek", "sched", "train", "xtags", "data", "seedf", "status",
        "sel", "test_all", "test_lowsim", "test_large3", "dev", "rr_all", "rr_lowsim", "cp", "gap_all", "gap_low", "query_cos",
        "target_doc_cos", "score_dir", "source", "notes", "checks"]
allrows = list(runs.values()) + means
with open(f"{D}/registry.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
    w.writeheader()
    for e in allrows:
        w.writerow(dict(e, checks="; ".join(e.get("checks", [])), members=None))
json.dump([{k: (e.get(k) if k != "checks" else e.get("checks", [])) for k in COLS + ["name", "mean", "members", "test_all_sd", "test_lowsim_sd", "gap_all_sd", "gap_low_sd"]} for e in allrows],
          open(f"{D}/registry.json", "w"), ensure_ascii=False, indent=0)

# ---------------------------------------------------------------- report
TABLES = [
    ("QAMPARI", "1_repro", "Q1. AMER reproduction (paper stack, LLM query encoder, frozen INF document embeddings)"),
    ("QAMPARI", "2a_inf", "Q2a. Frozen document encoder: INF-Retriever-v1-1.5B"),
    ("QAMPARI", "2b_nemotron", "Q2b. Frozen document encoder: Nemotron"),
    ("QAMPARI", "2c_qwen3", "Q2c. Frozen document encoder: Qwen3-Embedding"),
    ("QAMPARI", "3_joint", "Q3. Trained (joint) document encoder: INF-Retriever-v1-1.5B"),
    ("AmbigQA", "1_repro", "A1. AMER reproduction on AmbigQA"),
    ("AmbigQA", "2a_inf", "A2a. Frozen document encoder on AmbigQA: INF-Retriever-v1-1.5B"),
]


def order(e):
    return (e["fam"], e.get("mean", False), e.get("modek", "") != "S", e["name"])


def cell(v, sd=None):
    if v in (None, ""):
        return ""
    return f"{v} ±{sd}" if sd else str(v)


def table_rows(sec, catg):
    rows = [e for e in allrows if e["section"] == sec and e["category"] == catg]
    rows.sort(key=lambda e: (e["fam"], e["name"].startswith("mean"), e["name"]))
    # place mean rows right after their last member
    out, by_member = [], {}
    for m in [e for e in rows if e.get("mean")]:
        by_member[m["members"][-1]] = m
    for e in rows:
        if e.get("mean"):
            continue
        out.append(e)
        if e["run_id"] in by_member:
            out.append(by_member[e["run_id"]])
    return out


md = []
for sec, catg, title in TABLES:
    rows = table_rows(sec, catg)
    if not rows:
        continue
    joint = catg == "3_joint"
    md.append(f"\n### {title}\n")
    hdr = ["Run", "Mode", "Schedule", "Training", "Extras", "Data", "Seed", "Status", "Selection", "**Test all**", "**Test low-sim**",
           "Single counterpart", "Gap all", "Gap low-sim", "RR all / low-sim", "Query cos"] + (["Target-doc cos"] if joint else [])
    if catg == "1_repro":
        hdr = [h for h in hdr if h != "Data"]
    md.append("| " + " | ".join(hdr) + " |")
    md.append("|" + "---|" * len(hdr))
    fam = None
    for e in rows:
        if e["fam"] != fam:
            fam = e["fam"]
            md.append(f"| **{fam[2:]}** |" + " |" * (len(hdr) - 1))
        name = f"*{e['name']}*" if e.get("mean") else f"`{e['name']}`"
        rr = f"{e.get('rr_all','')} / {e.get('rr_lowsim','')}" if e.get("rr_all") else ""
        vals = OrderedDict([
            ("Run", name), ("Mode", e.get("modek", "")), ("Schedule", e.get("sched", "")), ("Training", e.get("train", "")),
            ("Extras", e.get("xtags", "")), ("Data", e.get("data", "")), ("Seed", e.get("seedf", "")), ("Status", e.get("status", "")),
            ("Selection", e.get("sel", "")),
            ("**Test all**", f"**{cell(e.get('test_all'), e.get('test_all_sd'))}**" if e.get("test_all") else ""),
            ("**Test low-sim**", f"**{cell(e.get('test_lowsim'), e.get('test_lowsim_sd'))}**" if e.get("test_lowsim") else ""),
            ("Single counterpart", f"`{e['cp']}`" if e.get("cp") else ""),
            ("Gap all", cell(e.get("gap_all"), e.get("gap_all_sd"))), ("Gap low-sim", cell(e.get("gap_low"), e.get("gap_low_sd"))),
            ("RR all / low-sim", rr), ("Query cos", e.get("query_cos", "") or ""), ("Target-doc cos", e.get("target_doc_cos", "") or ""),
        ])
        md.append("| " + " | ".join(str(vals[h]).replace("|", "/") for h in hdr) + " |")
open(f"{D}/tables.md", "w").write("\n".join(md) + "\n")

checks = [(e["run_id"], c) for e in allrows for c in e.get("checks", [])]
print(f"{len(runs)} runs, {len(means)} mean rows, {len(checks)} checks")
for c in checks:
    print("CHECK", *c)

# ---------------------------------------------------------------- markdown report + HTML page
import datetime
built = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
gloss = open(f"{D}/glossary.md").read()
nruns = sum(1 for e in runs.values() if e["mode"] in ("M", "S") and e["status"] != "ref")
head = f"""# AMER run registry ({built[:10]})

Every multi-query retrieval experiment in this repo launched on or after 2026-10-13: {nruns} runs, one row per run and seed,
plus {len(means)} seed-mean rows. Earlier runs (old 21M corpus, leaky test/gold data) are left out.

- Data: `reports/all_runs/registry.csv` (all columns, including notes, sources, dev scores, large third and score dirs).
- Interactive page with the same tables (filter, click a row for notes): `reports/all_runs/index.html`.
- Rebuild: `python training/inf_retriever/tools/all_runs/build_registry.py` (inputs: `reports/all_runs/catalog_*.csv`,
  `rescore_qampari.csv`; spec in `reports/all_runs/SPEC.md`; per-catalog notes in `catalog_*_notes.md`).

"""
open(OUT_MD, "w").write(head + gloss + "\n## Tables\n" + "\n".join(md) + "\n")
tpl = open(os.path.join(os.path.dirname(__file__), "template.html")).read()
page_rows = json.load(open(f"{D}/registry.json"))
html = (tpl.replace("__DATA__", json.dumps(page_rows, ensure_ascii=False))
           .replace("__GLOSSARY__", json.dumps(gloss, ensure_ascii=False))
           .replace("__META__", json.dumps({"built": built})))
open(f"{D}/index.html", "w").write(html)
print("wrote", OUT_MD, f"{D}/index.html")
