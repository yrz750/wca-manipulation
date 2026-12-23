#!/usr/bin/env bash
# Launch an FMoT run. Usage: CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC=4 scripts/launch_ddp.sh configs/v1_lowdata.json [--max-steps N]
set -euo pipefail
cd "$(dirname "$0")/.."
source ./env.sh
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_CUMEM_HOST_ENABLE=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS=1
exec "$FMOT_PYTHON" -m torch.distributed.run --standalone --nproc_per_node="${NPROC:-8}" \
  scripts/train_fmot.py --config "$1" "${@:2}"
