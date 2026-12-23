#!/usr/bin/env bash
# Fix the evaluation seeds once: run only the bridge's scripted-expert check and record, per task, the first
# <test_num> seeds it solves (starting at the bridge's 100000, eval seed 0). Evaluate with FMOT_SEED_LIST=<out>.
# Usage: GPUS="0 1 2 3" TASKS="..." [BRIDGE_SEED=1] scripts/gen_eval_seeds.sh <demo_clean|demo_randomized> <out.json> [test_num]
# BRIDGE_SEED: the bridge's --seed (first seed 100000 * (1 + BRIDGE_SEED)); the test seeds use 0, validation sets 1+.
set -euo pipefail
TASK_CONFIG=$1; OUT_JSON=$(realpath -m "$2"); TEST_NUM=${3:-50}
FMOT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$FMOT_ROOT/env.sh"
read -r -a TASKS <<< "${TASKS:?set TASKS}"
read -r -a GPU_LIST <<< "${GPUS:-0 1 2 3}"
TMP=$(mktemp -d "${OUT_JSON%.json}.parts.XXXX")
n=${#GPU_LIST[@]}; pids=()
for w in $(seq 0 $((n - 1))); do
  mine=(); for i in "${!TASKS[@]}"; do (( i % n == w )) && mine+=("${TASKS[$i]}"); done
  [ ${#mine[@]} -eq 0 ] && continue
  CUDA_VISIBLE_DEVICES="${GPU_LIST[$w]}" PYTHONPATH="$ROBOTWIN_ROOT" OMP_NUM_THREADS=4 FMOT_GEN_SEEDS="$TMP/worker_${w}.json" \
    "$ROBOTWIN_PYTHON" "$FMOT_ROOT/eval_root/run_bridge.py" "$ROBOTWIN_ROOT/eval_vla_bridge.py" --task_names "${mine[@]}" \
      --task_config "$TASK_CONFIG" --instruction_type unseen --ckpt_setting gen_seeds --checkpoint_ep 0 \
      --model_base_path "$FMOT_ROOT/eval_root" --vla_root "$FMOT_ROOT/eval_root" --save_root "$TMP/outputs" \
      --seed "${BRIDGE_SEED:-0}" --test_num "$TEST_NUM" > "$TMP/worker_${w}.log" 2>&1 &
  pids+=("$!")
done
failed=0; for p in "${pids[@]}"; do wait "$p" || failed=1; done
python3 - "$OUT_JSON" "$TMP" <<'PY'
import json, sys
from pathlib import Path
out, tmp = Path(sys.argv[1]), Path(sys.argv[2])
data = json.loads(out.read_text()) if out.exists() else {}
for f in sorted(tmp.glob("worker_*.json")):
    for cfg, tasks in json.loads(f.read_text()).items():
        data.setdefault(cfg, {}).update(tasks)
out.write_text(json.dumps(data, indent=1))
print({cfg: {t: len(s) for t, s in tasks.items()} for cfg, tasks in data.items()})
PY
exit $failed
