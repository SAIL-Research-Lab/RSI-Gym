#!/usr/bin/env bash
# Start Molmo2 (vLLM) on the 7 idlest GPUs, one server per GPU.
#
#   scripts/start_molmo.sh                 # auto-pick 7 GPUs
#   scripts/start_molmo.sh 0,1,2            # explicit GPUs
#   GPU_LIST=0,2 scripts/start_molmo.sh     # same, via the environment
#   WAIT=0 scripts/start_molmo.sh           # do not block until healthy
#
# Ports: 8122 + 100 * gpu  (configs/services.yaml). One server per GPU, so a
# rollout worker on gpu g talks to http://<host>:$((8122 + 100*g))/v1.
# Logs:  logs/services/molmo/g<gpu>.log   PIDs: logs/services/molmo/g<gpu>.pid
source "$(dirname "${BASH_SOURCE[0]}")/_services.sh"

N="${N:-7}"
WAIT="${WAIT:-1}"
[ $# -gt 0 ] && GPU_LIST="$1"
gpus="$(pick_gpus "$N")"
show_gpus
args=()
[ "$WAIT" = 1 ] && args+=(--wait)
start molmo "$gpus" "${args[@]}"
echo
echo "check:  harnesspai serve status molmo --gpus $gpus"
echo "stop:   harnesspai serve down molmo --gpus $gpus"
