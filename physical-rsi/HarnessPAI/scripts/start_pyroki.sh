#!/usr/bin/env bash
# Start the PyRoKi IK server on one free GPU (it can share a card).
#
#   scripts/start_pyroki.sh                 # auto-pick the idlest GPU
#   scripts/start_pyroki.sh 3                # explicit GPU
#   MIN_FREE_MIB=8000 scripts/start_pyroki.sh  # only cards with >= 8 GiB free
#
# Port: 8116 + 100 * gpu  (configs/services.yaml). PyRoKi is an IK/trajectory
# helper, not a perception service: rollouts use it only when their code calls
# solve_ik / trajectory planning (PYROKI_SERVICE_URL).
# Logs:  logs/services/pyroki/g<gpu>.log   PIDs: logs/services/pyroki/g<gpu>.pid
source "$(dirname "${BASH_SOURCE[0]}")/_services.sh"

WAIT="${WAIT:-1}"
MIN_FREE_MIB="${MIN_FREE_MIB:-2000}"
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
start pyroki "$gpus" "${args[@]}"
echo
echo "check:  harnesspai serve status pyroki --gpus $gpus"
echo "stop:   harnesspai serve down pyroki --gpus $gpus"
