#!/usr/bin/env bash
# Evaluate an FMoT run on the 10-task low-data protocol with the official RoboTwin bridge.
# Usage: GPUS="0 1 2 3" [TASKS="..."] [FMOT_SEED_LIST=seeds.json] scripts/eval_robotwin.sh <run_dir> <step> <demo_clean|demo_randomized> [test_num]
# FMOT_SCHEDULE=plan_act selects the plan-then-act sampler (default joint).
# With FMOT_SEED_LIST (scripts/gen_eval_seeds.sh) every model is evaluated on the same seeds; see eval_root/run_bridge.py.
set -euo pipefail
RUN_DIR=$1; STEP=$2; TASK_CONFIG=$3; TEST_NUM=${4:-50}
FMOT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$FMOT_ROOT/env.sh"
PYTHON="$ROBOTWIN_PYTHON"
BRIDGE="$ROBOTWIN_ROOT/eval_vla_bridge.py"   # official LiLa-WAM bridge ($LILA_BASELINE/source/eval_vla_bridge.py)
NAME=$(basename "$RUN_DIR")
SETTING="${NAME}_step${STEP}"
# seed lists other than the test lists and the contact-field selection go into the output name (else runs overwrite)
case $(basename "${FMOT_SEED_LIST:-}") in ""|full50_seed0.json|plan2_10tasks_seed0.json) SEED_TAG="";;
  *) SEED_TAG=_$(basename "${FMOT_SEED_LIST%.json}");; esac
if [ -n "${FMOT_CC_GATE:-}" ]; then : "${FMOT_CC_FIELDS_TAG:=gate$(basename "${FMOT_CC_GATE%.json}")}"
elif [ -n "${FMOT_CC_FIELDS+x}" ]; then f=${FMOT_CC_FIELDS//,/-}; : "${FMOT_CC_FIELDS_TAG:=${f:-nofields}}"; fi
OUT=$FMOT_EVAL/${SETTING}_${TASK_CONFIG}_x${TEST_NUM}${FMOT_SEED_LIST:+_fixedseeds}${SEED_TAG}${FMOT_SCHEDULE:+_$FMOT_SCHEDULE}${FMOT_EVAL_PROMPT:+_prompt$FMOT_EVAL_PROMPT}${FMOT_PRIOR:+_prior$FMOT_PRIOR}${FMOT_CC_MODE:+_cc$FMOT_CC_MODE}${FMOT_CC_NOISE_PX:+_n$FMOT_CC_NOISE_PX}${FMOT_CC_ROT_NOISE_DEG:+_rot$FMOT_CC_ROT_NOISE_DEG}${FMOT_TASK_SHIFT:+_shift$FMOT_TASK_SHIFT}${FMOT_EXEC:+_exec$FMOT_EXEC}${FMOT_PACE_HMAX:+_h$FMOT_PACE_HMAX}${FMOT_CC_ADVANCE:+_adv$FMOT_CC_ADVANCE}${FMOT_CC_FIELDS_TAG:+_f$FMOT_CC_FIELDS_TAG}
read -r -a TASKS <<< "${TASKS:-adjust_bottle grab_roller hanging_mug move_stapler_pad open_microwave press_stapler scan_object stack_blocks_two stamp_seal turn_switch}"
read -r -a GPU_LIST <<< "${GPUS:-0 1 2 3}"

# The bridge loads <model_base>/checkpoints_vla/<setting>/checkpoint_epoch_<ep>.pt and <model_base>/<config_path>.
mkdir -p "$FMOT_ROOT/eval_root/checkpoints_vla/$SETTING" "$FMOT_ROOT/eval_root/configs" "$OUT/logs" "$OUT/results" "$OUT/outputs"
ln -sfn "$LILA_BASELINE/inputs/stat-500-all.json" "$FMOT_ROOT/eval_root/stat-500-all.json"
ln -sfn "$RUN_DIR/checkpoint_step_${STEP}.pt" "$FMOT_ROOT/eval_root/checkpoints_vla/$SETTING/checkpoint_epoch_${STEP}.pt"
ln -sfn "$RUN_DIR/config.json" "$FMOT_ROOT/eval_root/configs/${NAME}.json"

n=${#GPU_LIST[@]}; pids=()
for w in $(seq 0 $((n - 1))); do
  mine=(); for i in "${!TASKS[@]}"; do (( i % n == w )) && mine+=("${TASKS[$i]}"); done
  CUDA_VISIBLE_DEVICES="${GPU_LIST[$w]}" PYTHONPATH="$ROBOTWIN_ROOT" OMP_NUM_THREADS=4 \
    "$PYTHON" "$FMOT_ROOT/eval_root/run_bridge.py" "$BRIDGE" --task_names "${mine[@]}" --task_config "$TASK_CONFIG" --instruction_type unseen \
      --ckpt_setting "$SETTING" --checkpoint_ep "$STEP" --model_base_path "$FMOT_ROOT/eval_root" \
      --norm_stats_path stat-500-all.json --config_path "configs/${NAME}.json" \
      --vla_root "$FMOT_ROOT/eval_root" --save_root "$OUT/outputs" \
      --result_json "$OUT/results/worker_${w}.json" --seed 0 --test_num "$TEST_NUM" \
      > "$OUT/logs/worker_${w}.log" 2>&1 &
  pids+=("$!")
done
failed=0; for p in "${pids[@]}"; do wait "$p" || failed=1; done
python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); res = []
for f in sorted((root / "results").glob("worker_*.json")):
    res += json.loads(f.read_text()).get("results", [])
ok, n = sum(int(r.get("success", 0)) for r in res), sum(int(r.get("test_num", 0)) for r in res)
s = {"tasks": len(res), "success": ok, "episodes": n, "success_rate": ok / n if n else None,
     "per_task": {r["task_name"]: f'{r.get("success")}/{r.get("test_num")}' for r in res}}
(root / "summary.json").write_text(json.dumps(s, indent=2)); print(json.dumps(s, indent=2))
PY
exit $failed
