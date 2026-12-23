#!/usr/bin/env bash
# Fixed-seed 50-task evaluation on this server: one checkpoint, one or more task configs in order; WORKERS lists one GPU
# id per sim worker (2 per 24 GB card at most). FMOT_PRIOR selects the stage-2 task-prior inputs (default robot).
# Usage: WORKERS="0 0 1 1 2 3 3" scripts/eval_local.sh <run_dir> <step> <demo_clean|demo_randomized>...
set -uo pipefail
RUN=$1; STEP=$2; shift 2
cd "$(dirname "$0")/.."
source env.sh
export FMOT_SEED_LIST=$FMOT_EVAL/seeds/full50_seed0.json GPUS="$WORKERS"
for CFG in "$@"; do
  export TASKS="$(python3 -c "import json,sys; print(' '.join(sorted(json.load(open(sys.argv[1]))[sys.argv[2]])))" $FMOT_SEED_LIST $CFG)"
  echo "[$(date -Is)] $(basename $RUN) step $STEP, $CFG, prior ${FMOT_PRIOR:-robot}, workers $GPUS"
  scripts/eval_robotwin.sh $RUN $STEP $CFG 50 | tail -3
  echo "[$(date -Is)] EVAL_DONE $CFG"
done
