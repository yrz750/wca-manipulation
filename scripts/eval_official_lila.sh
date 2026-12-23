#!/usr/bin/env bash
# Evaluate an official LiLa-WAM checkpoint with the official bridge + official robotwin_infer on our fixed seeds.
# Usage: GPUS="4 4 5 5 6 6 7 7" FMOT_SEED_LIST=<seeds.json> scripts/eval_official_lila.sh <eval_root> <setting> <epoch> <demo_clean|demo_randomized> [test_num]
#   <eval_root>/checkpoints_vla/<setting>/{checkpoint_epoch_<epoch>.pt, config.yaml}, <eval_root>/stat-500-all.json
set -euo pipefail
ROOT=$1; SETTING=$2; EP=$3; TASK_CONFIG=$4; TEST_NUM=${5:-50}
FMOT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$FMOT_ROOT/env.sh"
OUT=$FMOT_EVAL/official_${SETTING}_${TASK_CONFIG}_x${TEST_NUM}${FMOT_SEED_LIST:+_fixedseeds}
read -r -a TASKS <<< "${TASKS:-$(python3 -c "import json,sys; print(' '.join(sorted(json.load(open(sys.argv[1]))[sys.argv[2]])))" $FMOT_SEED_LIST $TASK_CONFIG)}"
read -r -a GPU_LIST <<< "${GPUS:-4 5 6 7}"
mkdir -p "$OUT/logs" "$OUT/results" "$OUT/outputs"
n=${#GPU_LIST[@]}; pids=()
for w in $(seq 0 $((n - 1))); do
  mine=(); for i in "${!TASKS[@]}"; do (( i % n == w )) && mine+=("${TASKS[$i]}"); done
  [ ${#mine[@]} -eq 0 ] && continue
  CUDA_VISIBLE_DEVICES="${GPU_LIST[$w]}" PYTHONPATH="$ROBOTWIN_ROOT" OMP_NUM_THREADS=4 FMOT_OFFICIAL_INFER=1 \
    "$ROBOTWIN_PYTHON" "$FMOT_ROOT/eval_root/run_bridge.py" "$ROBOTWIN_ROOT/eval_vla_bridge.py" --task_names "${mine[@]}" \
      --task_config "$TASK_CONFIG" --instruction_type unseen --ckpt_setting "$SETTING" --checkpoint_ep "$EP" \
      --model_base_path "$ROOT" --norm_stats_path stat-500-all.json --config_path unused.yaml \
      --vla_root "$LILA_BASELINE/source" --save_root "$OUT/outputs" \
      --result_json "$OUT/results/worker_${w}.json" --seed 0 --test_num "$TEST_NUM" > "$OUT/logs/worker_${w}.log" 2>&1 &
  pids+=("$!")
done
failed=0; for p in "${pids[@]}"; do wait "$p" || failed=1; done
python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); res = []
for f in sorted((root / "results").glob("worker_*.json")):
    res += json.loads(f.read_text()).get("results", [])
ok, n = sum(int(r["success"]) for r in res), sum(int(r["test_num"]) for r in res)
s = {"tasks": len(res), "success": ok, "episodes": n, "success_rate": ok / n if n else None,
     "per_task": {r["task_name"]: f'{r["success"]}/{r["test_num"]}' for r in res}}
(root / "summary.json").write_text(json.dumps(s, indent=2)); print(json.dumps({k: s[k] for k in ("tasks", "success", "episodes", "success_rate")}))
PY
exit $failed
