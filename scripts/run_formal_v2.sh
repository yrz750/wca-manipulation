#!/usr/bin/env bash
# Formal run supervisor (v2): preflight, then train; on an abnormal exit relaunch (resumes from last.pt), up to 20 times.
#   NPROC=2|4  RESUME=1 (continue an existing run: preflight --resume)  ENVFILE=<machine env, sourced before env.sh>
# Usage: scripts/run_formal_v2.sh <config> <gpus csv> [--expect-human] [prewarm dirs...]
set -uo pipefail
CFG=$1; GPUS=$2; shift 2
EXPECT=""; [ "${1:-}" = "--expect-human" ] && { EXPECT="--expect-human"; shift; }
cd "$(dirname "$0")/.."
[ -n "${ENVFILE:-}" ] && source "$ENVFILE"
source env.sh
NPROC=${NPROC:-2}
log() { echo "[$(date -Is)] $*"; }
for d in "$@"; do log "prewarm $d"; ionice -c2 -n0 cat $d/*.npy $d/frames.bin > /dev/null; done
$FMOT_PYTHON scripts/checks/preflight.py $CFG --nproc $NPROC $EXPECT ${RESUME:+--resume} > /tmp/preflight_$(basename $CFG .json).log 2>&1 \
  || { log "PREFLIGHT FAILED (see /tmp/preflight_$(basename $CFG .json).log)"; exit 1; }
log "preflight passed (nproc $NPROC${RESUME:+, resume})"
OUT=$(python3 -c "import json,os,sys; print(os.path.expandvars(json.load(open(sys.argv[1]))['output_dir']))" $CFG)
STEPS=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['train']['steps'])" $CFG)
for attempt in $(seq 1 21); do
  log "launch attempt $attempt on GPUs $GPUS (nproc $NPROC)"
  CUDA_VISIBLE_DEVICES=$GPUS NPROC=$NPROC scripts/launch_ddp.sh $CFG >> $OUT.launch.log 2>&1
  [ -f $OUT/checkpoint_step_$STEPS.pt ] && { log "FINISHED"; exit 0; }
  log "exited without final checkpoint (last step $(cat $OUT/last_step.txt 2>/dev/null)); relaunching in 60 s"
  sleep 60
done
log "GAVE UP after 21 attempts"; exit 1
