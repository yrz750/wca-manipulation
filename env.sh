# Machine-specific roots for LiLa-FMoT. Edit on a new server, then `source env.sh`.
# Configs refer to these as ${VAR}; scripts source this file.
export LILA_BASELINE=${LILA_BASELINE:-./third_party/LiLa-WAM}  # source/ inputs/ artifacts/
export FMOT_DATA=${FMOT_DATA:-./data/fmot_data}      # robot task roots, EgoDex audits/caches
export FMOT_RUNS=${FMOT_RUNS:-./runs}      # training outputs
export FMOT_EVAL=${FMOT_EVAL:-./eval_outputs}      # RoboTwin evaluation outputs
export EGODEX_RAW=${EGODEX_RAW:-./data/egodex_raw}   # downloaded/extracted EgoDex
export FMOT_PYTHON=${FMOT_PYTHON:-python3}  # training env
export ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-./third_party/RoboTwin}                                  # RoboTwin @30954692
export ROBOTWIN_PYTHON=${ROBOTWIN_PYTHON:-python3}          # sim env (CUDA/Vulkan wrapper)
