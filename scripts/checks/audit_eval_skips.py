"""Why were seeds skipped in fixed-seed evaluations? (eval_root/run_bridge.py logs: "setup failed (seed S, attempt k/5): msg",
"SKIPPED seed S"). A skip is infrastructure if any attempt failed on GPU memory or on a robot left without planners
(the run_bridge retry bug fixed 2026-11-03); otherwise it is RoboTwin's own instability check.

  python3 scripts/checks/audit_eval_skips.py <eval dir>...   (an eval dir holds logs/worker_*.log)
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

INFRA = re.compile(r"out of memory|planner|cannot create buffer|CUDA error|ErrorOutOfDeviceMemory", re.I)
for d in map(Path, sys.argv[1:]):
    infra, stable = defaultdict(set), defaultdict(set)
    for log in sorted(d.glob("logs/worker_*.log")):
        task, msgs = None, defaultdict(list)
        for line in log.read_text(errors="replace").splitlines():
            m = re.search(r"Task Name: \x1b\[0m|Task Name: (\S+?)\x1b|Task Name: (\S+)", line)
            if "Task Name:" in line:
                task = re.sub(r"\x1b\[[0-9;]*m", "", line).split("Task Name:")[1].split()[0]
            m = re.search(r"setup failed \(seed (\d+), attempt \d+/\d+\): (.*)", line)
            if m:
                msgs[(task, m.group(1))].append(m.group(2))
            m = re.search(r"SKIPPED seed (\d+)", line)
            if m:
                key = (task, m.group(1))
                (infra if any(INFRA.search(x) for x in msgs[key]) else stable)[task].add(int(m.group(1)))
    n_i, n_s = sum(map(len, infra.values())), sum(map(len, stable.values()))
    print(f"== {d.name}: {n_i} infrastructure skips in {len(infra)} tasks, {n_s} stability skips in {len(stable)} tasks")
    for t in sorted(infra):
        print(f"   INFRA {t}: {len(infra[t])} seeds")
