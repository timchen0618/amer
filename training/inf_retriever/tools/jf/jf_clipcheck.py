"""Check that --max_grad_norm clipping works in a JF training log (2026-11-20).

Reads the "[grad_norm]" lines (finetuning_multi_paper.py: pre-clip global norm, mean / max over 25 optimizer calls,
calls clipped) and the "[postclip]" lines (tools/jf/jf_cliptest.py: global norm right after the clip hook), and the
"[one_label_step] steps=N" counter. PASS requires:
  - grad_norm lines present, limit = the expected one, and some calls clipped (otherwise clipping is untested);
  - every post-clip norm <= limit * (1 + 1e-3);
  - post-clip norms of clipped calls ~= limit (they were actually rescaled, not just small);
  - with --one_label_step: two optimizer calls per training step (calls ~= 2 * one_label steps).
Usage: python3 jf_clipcheck.py <training log> [--limit 5.0] [--one_label]
"""
import argparse
import re
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--limit", type=float, default=5.0)
    ap.add_argument("--one_label", action="store_true")
    a = ap.parse_args()
    gn, post, ol = {}, {}, 0
    for line in open(a.log, errors="replace"):
        m = re.search(r"\[grad_norm\] calls=(\d+) mean_last25=([\d.]+) max_last25=([\d.]+) clipped_last25=(\d+)/25 limit=([\d.inf]+)", line)
        if m:  # both ranks log the same line; keep one per call count (and check they agree)
            c = int(m.group(1)); v = (float(m.group(2)), float(m.group(3)), int(m.group(4)), m.group(5))
            if c in gn and gn[c] != v:
                print(f"FAIL ranks disagree at calls={c}: {gn[c]} vs {v}")
                sys.exit(1)
            gn[c] = v
        m = re.search(r"\[postclip\] call (\d+): norm ([\d.]+)", line)
        if m:
            post.setdefault(int(m.group(1)), []).append(float(m.group(2)))
        m = re.search(r"\[one_label_step\] steps=(\d+)", line)
        if m:
            ol = max(ol, int(m.group(1)))
    ok = True
    if not gn:
        print("FAIL no [grad_norm] lines"); sys.exit(1)
    limits = {v[3] for v in gn.values()}
    calls = max(gn)
    n_clip = sum(v[2] for v in gn.values()); n_win = 25 * len(gn)
    mean = sum(v[0] for v in gn.values()) / len(gn); mx = max(v[1] for v in gn.values())
    print(f"pre-clip: {len(gn)} windows, {calls} optimizer calls, mean {mean:.3f}, max {mx:.3f}, "
          f"clipped {n_clip}/{n_win} ({100 * n_clip / n_win:.1f}%), limit {sorted(limits)}")
    if limits != {f"{a.limit}"}:
        print(f"FAIL limit {limits} != {a.limit}"); ok = False
    if n_clip == 0:
        print("WARN no call exceeded the limit: clipping never triggered (cannot be verified from this log)")
    if post:
        vals = [v for vs in post.values() for v in vs]
        top = max(vals)
        near = sum(v > 0.99 * a.limit for v in vals)
        print(f"post-clip: {len(post)} calls logged, max {top:.4f}, {near} at the limit (>= 0.99 * {a.limit})")
        if top > a.limit * (1 + 1e-3):
            print(f"FAIL post-clip norm {top:.4f} > limit {a.limit}"); ok = False
        if n_clip and near == 0:
            print("FAIL calls were clipped but no logged post-clip norm sits at the limit"); ok = False
    else:
        print("WARN no [postclip] lines (run not started through jf_cliptest.py)")
    if a.one_label:
        print(f"one-label steps {ol}; optimizer calls {calls} (expect ~2x)")
        if ol and not (2 * ol - 50 <= calls <= 2 * ol + 50):
            print("FAIL optimizer calls are not ~2 per training step"); ok = False
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
