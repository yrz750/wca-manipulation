#!/usr/bin/env bash
# Validation-seed evaluation (design v4 §6.2: seeds disjoint from the test seeds, used only to choose the contact
# fields / gate): one checkpoint, one or more task configs; WORKERS lists one GPU id per sim worker.
# Usage: WORKERS="0 0 1 1" [FMOT_CC_FIELDS=where,how | FMOT_CC_GATE=<gate.json> | FMOT_CC_MODE=none] \
#          scripts/eval_val.sh <run_dir> <step> <demo_clean|demo_randomized>...
set -uo pipefail
RUN=$1; STEP=$2; shift 2
cd "$(dirname "$0")/.."
source env.sh
export FMOT_SEED_LIST=$FMOT_EVAL/seeds/val50_seed1.json GPUS="$WORKERS"
export FMOT_CC_ANCHORS=$FMOT_DATA/cc_anchors_val FMOT_CC_ADVANCE=robust
N=${VAL_NUM:-20}
for CFG in "$@"; do
  export TASKS="$(python3 -c "import json,sys; print(' '.join(sorted(json.load(open(sys.argv[1]))[sys.argv[2]])))" $FMOT_SEED_LIST $CFG)"
  echo "[$(date -Is)] VAL $(basename $RUN) step $STEP, $CFG, mode ${FMOT_CC_MODE:-oracle}, fields ${FMOT_CC_FIELDS-all}, gate ${FMOT_CC_GATE:-none}, workers $GPUS"
  scripts/eval_robotwin.sh $RUN $STEP $CFG $N | tail -3
  echo "[$(date -Is)] EVAL_DONE $CFG"
done
