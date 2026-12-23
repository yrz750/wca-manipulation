#!/usr/bin/env bash
# Stage-2 chain: wait until this arm's stage-1 supervisor reports FINISHED, run the stage-2 preflight, then train with
# auto-resume (up to 20 relaunches). ENVFILE=<machine env>  NPROC=<gpus>
# Usage: scripts/run_stage2.sh <stage-1 supervisor log> <stage-2 config> <gpus csv> <final|control>
set -uo pipefail
S1LOG=$1; CFG=$2; GPUS=$3; ARM=$4
cd "$(dirname "$0")/.."
[ -n "${ENVFILE:-}" ] && source "$ENVFILE"
source env.sh
NPROC=${NPROC:-2}
log() { echo "[$(date -Is)] $*"; }
log "waiting for stage 1 to finish ($S1LOG)"
until grep -q "FINISHED" "$S1LOG"; do
  grep -qE "GAVE UP|PREFLIGHT FAILED" "$S1LOG" && { log "stage 1 did not finish cleanly; not starting stage 2"; exit 1; }
  sleep 300
done
log "stage 1 finished"
RESUME_FLAG=""
OUT=$(python3 -c "import json,os,sys; print(os.path.expandvars(json.load(open(sys.argv[1]))['output_dir']))" $CFG)
[ -f $OUT/last.pt ] && RESUME_FLAG="--resume"
$FMOT_PYTHON scripts/checks/preflight_stage2.py $CFG --nproc $NPROC --arm $ARM $RESUME_FLAG > /tmp/preflight_stage2_$ARM.log 2>&1 \
  || { log "STAGE-2 PREFLIGHT FAILED (see /tmp/preflight_stage2_$ARM.log)"; exit 1; }
log "stage-2 preflight passed"
STEPS=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['train']['steps'])" $CFG)
for attempt in $(seq 1 21); do
  log "stage 2 launch attempt $attempt on GPUs $GPUS (nproc $NPROC)"
  CUDA_VISIBLE_DEVICES=$GPUS NPROC=$NPROC scripts/launch_ddp.sh $CFG >> $OUT.launch.log 2>&1
  [ -f $OUT/checkpoint_step_$STEPS.pt ] && { log "FINISHED"; exit 0; }
  log "exited without final checkpoint (last step $(cat $OUT/last_step.txt 2>/dev/null)); relaunching in 60 s"
  sleep 60
done
log "GAVE UP after 21 attempts"; exit 1
