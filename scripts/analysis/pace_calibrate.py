"""PACE (arXiv 2606.00537) valley thresholds per task from the training demonstrations (no evaluation data).

Per arm (joint commands only, grippers excluded): speed v_j = ||q_{j+1} - q_j||, Savitzky-Golay smoothed; local minima at
least d_min apart cut each demonstration into segments; a segment's contrast is min(peak - v_start, peak - v_end); the
task threshold is the 5th percentile of the positive contrasts. Defaults scale the paper's (L = 50: window 11, d_min 10)
to our 32-step chunks (window 7, d_min 6). Also prints how often the rule would cut a 32-step demonstration window.

  python scripts/analysis/pace_calibrate.py --packed ${FMOT_DATA}/packed_robotwin50 --out $FMOT_DATA/pace_thresholds.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, savgol_filter

ARMS = {"left": slice(0, 6), "right": slice(7, 13)}  # 14-D qpos action: 6 joints + gripper per arm


def smoothed_speed(q, window, order):
    v = np.linalg.norm(np.diff(q, axis=0), axis=1)
    return savgol_filter(v, window, order) if len(v) >= window else v


def contrasts(v, d_min):
    cuts = sorted({0, len(v) - 1} | set(find_peaks(-v, distance=d_min)[0].tolist()))
    out = []
    for u, w in zip(cuts[:-1], cuts[1:]):
        peak = v[u:w + 1].max()
        c = min(peak - v[u], peak - v[w])
        if c > 0:
            out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=7)
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--d-min", type=int, default=6)
    ap.add_argument("--percentile", type=float, default=5.0)
    args = ap.parse_args()
    eps = [e for e in json.load(open(Path(args.packed) / "episodes.json")) if e["split"] == "demo_clean"]
    action = np.load(Path(args.packed) / "arrays.npz", mmap_mode="r")["action"]
    by_task = {}
    for e in eps:
        by_task.setdefault(e["task"], []).append(e)
    thr = {}
    for t, es in sorted(by_task.items()):
        cs = []
        for e in es[:50]:
            q = np.asarray(action[e["start"]:e["start"] + e["length"]], np.float64)
            for sl in ARMS.values():
                cs += contrasts(smoothed_speed(q[:, sl], args.window, args.order), args.d_min)
        thr[t] = float(np.percentile(cs, args.percentile)) if cs else float("inf")
    json.dump({"params": {"window": args.window, "order": args.order, "d_min": args.d_min, "percentile": args.percentile},
               "threshold": thr}, open(args.out, "w"), indent=1)
    print(f"{len(thr)} tasks; thresholds min {min(thr.values()):.4f} median {np.median(list(thr.values())):.4f} max {max(thr.values()):.4f}")


if __name__ == "__main__":
    main()
