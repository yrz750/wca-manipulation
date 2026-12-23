"""Per-task comparison of two eval summaries (scripts/eval_robotwin.sh output).

  python3 scripts/compare_eval.py <base summary.json> <new summary.json> [--out compare.json]

Overall difference gets a 95% interval from a task-stratified bootstrap over episodes.
"""

import argparse
import json
import random


def load(path):
    s = json.load(open(path))
    return {t: tuple(int(x) for x in v.split("/")) for t, v in s["per_task"].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    a, b = load(args.base), load(args.new)
    tasks = sorted(set(a) & set(b))
    rows = []
    print(f"{'task':20s} {'base':>7s} {'new':>7s} {'delta':>7s}")
    for t in tasks:
        (sa, na), (sb, nb) = a[t], b[t]
        rows.append({"task": t, "base": sa / na, "new": sb / nb, "delta": sb / nb - sa / na})
        print(f"{t:20s} {sa:3d}/{na:<3d} {sb:3d}/{nb:<3d} {100 * (sb / nb - sa / na):+6.1f}")
    base = sum(a[t][0] for t in tasks) / sum(a[t][1] for t in tasks)
    new = sum(b[t][0] for t in tasks) / sum(b[t][1] for t in tasks)
    rng = random.Random(0)
    diffs = []
    for _ in range(args.boot):
        d = 0.0
        for t in tasks:
            (sa, na), (sb, nb) = a[t], b[t]
            pa = sum(rng.random() < sa / na for _ in range(na)) / na
            pb = sum(rng.random() < sb / nb for _ in range(nb)) / nb
            d += pb - pa
        diffs.append(d / len(tasks))
    diffs.sort()
    lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs))]
    print(f"{'mean':20s} {100 * base:6.1f}% {100 * new:6.1f}% {100 * (new - base):+6.1f}  "
          f"(95% CI {100 * lo:+.1f} .. {100 * hi:+.1f}; tasks up {sum(r['delta'] > 0 for r in rows)}, "
          f"down {sum(r['delta'] < 0 for r in rows)})")
    if args.out:
        json.dump({"base": args.base, "new": args.new, "rows": rows, "mean_base": base, "mean_new": new,
                   "delta_ci95": [lo, hi]}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
