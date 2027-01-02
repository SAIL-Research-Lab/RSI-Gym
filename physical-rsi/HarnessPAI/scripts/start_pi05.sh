#!/usr/bin/env bash
# Start the pi0.5 policy server (openpi, LIBERO checkpoint) on one free GPU.
#
#   scripts/start_pi05.sh                   # auto-pick the idlest GPU
#   scripts/start_pi05.sh 1                  # explicit GPU
#   MIN_FREE_MIB=60000 scripts/start_pi05.sh # only cards with >= 60 GiB free
#   WAIT=0 scripts/start_pi05.sh             # do not block until healthy
#
# Port: 8000 (single instance; configs/services.yaml has gpu_stride 0). The first
# start compiles JAX kernels and can take several minutes.
# Logs:  logs/services/pi05/g<gpu>.log     PIDs: logs/services/pi05/g<gpu>.pid
source "$(dirname "${BASH_SOURCE[0]}")/_services.sh"

WAIT="${WAIT:-1}"
MIN_FREE_MIB="${MIN_FREE_MIB:-60000}"
[ $# -gt 0 ] && GPU_LIST="$1"
if [ -n "${GPU_LIST:-}" ]; then
  gpus="$GPU_LIST"
else
  gpus="$( cd "$ROOT" && "$CORE_PY" -m harnesspai.infra.gpu \
             --count 1 --min-free "$MIN_FREE_MIB" --csv )"
fi
show_gpus
args=()
[ "$WAIT" = 1 ] && args+=(--wait)
start pi05 "$gpus" "${args[@]}"
echo
echo "check:  harnesspai serve status pi05 --gpus $gpus"
echo "stop:   harnesspai serve down pi05 --gpus $gpus"
