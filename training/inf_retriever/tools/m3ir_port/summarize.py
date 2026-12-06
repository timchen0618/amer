"""Tables for the ARE port (results/m3ir_port/<tag>/{dev,test}/scores.json, written by eval.sbatch). CPU, seconds.

Selection rule, fixed before any trained result was seen (2026-12-06): per run, the checkpoint with the highest dev
MRecall@100 (RRF for K > 1; K = 1 has one list, so rr = rrf); ties -> earlier step. Test is reported at that
checkpoint, plus at step-1500 (~2.2 epochs = Multi3IR's training length in epochs) and step-5000 (their step count).

    python summarize.py [tag ...]   (default: every tag except smoke)  -> markdown on stdout
"""
import glob
import json
import os
import re
import sys

R = "/scratch/hc3337/projects/autoregressive/results/m3ir_port"
COLS = [("mrecall@100_all", "MR@100"), ("recall@100_all", "R@100"), ("mrecall@10_all", "MR@10"), ("recall@10_all", "R@10"),
        ("mrecall@100_lowsim", "MR@100 lowsim"), ("mrecall@100_large", "MR@100 large")]


def load(tag, split):
    p = f"{R}/{tag}/{split}/scores.json"
    if not os.path.exists(p):
        return {}
    out = {}
    for key, m in json.load(open(p)).items():
        _, name, agg = key.split("|")
        out[(name, agg)] = m
    return out


def step_of(name):
    m = re.search(r"__step-(\d+)$", name)
    return int(m.group(1)) if m else -1


def main():
    tags = sys.argv[1:] or sorted(os.path.basename(d) for d in glob.glob(f"{R}/*") if os.path.isdir(d)
                                   and os.path.basename(d) not in ("smoke", "logs"))
    print("| run | ckpt | merge | dev MR@100 | " + " | ".join(f"test {c}" for _, c in COLS) + " |")
    print("|---|---|---|---|" + "---|" * len(COLS))
    for tag in tags:
        dev, test = load(tag, "dev"), load(tag, "test")
        names = sorted({n for n, _ in list(dev) + list(test)}, key=lambda n: (step_of(n), n))
        trained = [n for n in names if step_of(n) >= 0]
        rows = []
        if trained:
            scored = [(dev[(n, "rrf")]["mrecall@100_all"], -step_of(n), n) for n in trained if (n, "rrf") in dev]
            if scored:
                best = max(scored)[2]
                rows.append(("dev-selected", best))
            for s in (1500, 5000):
                n = next((x for x in trained if step_of(x) == s), None)
                if n:
                    rows.append((f"step-{s}", n))
        else:
            rows = [("", n) for n in names]
        for label, n in rows:
            for agg in ("rrf", "rr"):
                d = dev.get((n, agg), {}).get("mrecall@100_all", float("nan"))
                t = test.get((n, agg), {})
                print(f"| {tag} | {label} {n.split('__')[-1]} | {agg} | {d:.2f} | "
                      + " | ".join(f"{t.get(k, float('nan')):.2f}" for k, _ in COLS) + " |")
    print()
    print("Dev MRecall@100 (RRF) by step:")
    for tag in tags:
        dev = load(tag, "dev")
        pts = sorted((step_of(n), m["mrecall@100_all"]) for (n, a), m in dev.items() if a == "rrf" and step_of(n) >= 0)
        if pts:
            print(f"  {tag}: " + "  ".join(f"{s}:{v:.2f}" for s, v in pts))


if __name__ == "__main__":
    main()
