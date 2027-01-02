#!/usr/bin/env bash
# Start SAM3 on the 7 idlest GPUs, one server per GPU.
#
#   scripts/start_sam.sh                    # auto-pick 7 GPUs
#   scripts/start_sam.sh 0,1,2               # explicit GPUs
#   WAIT=0 scripts/start_sam.sh              # do not block until healthy
#
# Ports: 8114 + 100 * gpu  (configs/services.yaml). Rollouts pick the instance for
# their GPU through SAM3_SERVICE_URL, which harnesspai sets per worker.
# Logs:  logs/services/sam3/g<gpu>.log    PIDs: logs/services/sam3/g<gpu>.pid
source "$(dirname "${BASH_SOURCE[0]}")/_services.sh"

N="${N:-7}"
WAIT="${WAIT:-1}"
[ $# -gt 0 ] && GPU_LIST="$1"
gpus="$(pick_gpus "$N")"
show_gpus
args=()
[ "$WAIT" = 1 ] && args+=(--wait)
start sam3 "$gpus" "${args[@]}"
echo
echo "check:  harnesspai serve status sam3 --gpus $gpus"
echo "stop:   harnesspai serve down sam3 --gpus $gpus"
