#!/usr/bin/env bash
# Evaluate an evolved LIBERO code package: every selected GPU runs PER_GPU
# simulators concurrently (one episode = one process).
#
#   scripts/run_eval_libero.sh libero_object task0
#   scripts/run_eval_libero.sh libero_object task0 0,1,2,3        # explicit GPUs
#   PER_GPU=5 EPISODES=0-50 scripts/run_eval_libero.sh libero_goal task3
#   SUITES=libero_object scripts/run_eval_libero.sh libero_object task0   # base only
#   PACKAGE=third_party/cap-x/capx/eva/code_library/libero/object/task0 \
#       scripts/run_eval_libero.sh libero_object task0            # explicit package
#
# Defaults: base + swap + task suites, episodes 0-50 (end exclusive), 7 idlest GPUs,
# 5 envs per GPU. Requires SAM3 + Molmo on the same GPUs and pi0.5 on :8000
# (scripts/start_sam.sh, start_molmo.sh, start_pi05.sh, start_pyroki.sh).
# Output: runs/libero/<suite>/4_eval/<task_pkg>__<ts>/{summary.md,summary.json,<suite>/ep*/}
source "$(dirname "${BASH_SOURCE[0]}")/_services.sh"

SUITE="${1:?usage: $0 <suite> <task_pkg> [gpus]}"
TASK_PKG="${2:?usage: $0 <suite> <task_pkg> [gpus]}"
[ $# -ge 3 ] && GPU_LIST="$3"
PER_GPU="${PER_GPU:-5}"
EPISODES="${EPISODES:-0-50}"
N="${N:-7}"
SUITES="${SUITES:-$SUITE,${SUITE}_swap,${SUITE}_task}"
PACKAGE="${PACKAGE:-}"

gpus="$(pick_gpus "$N")"
show_gpus
echo "[eval] $SUITE/$TASK_PKG  suites=$SUITES  episodes=$EPISODES  gpus=$gpus  per_gpu=$PER_GPU"
[ -n "$PACKAGE" ] && echo "[eval] package=$PACKAGE"

cd "$ROOT"
extra=()
[ -n "$PACKAGE" ] && extra+=(--package "$PACKAGE")
exec "$CORE_PY" -m harnesspai.execution.evaluate \
  --suite "$SUITE" --task-pkg "$TASK_PKG" --suites "$SUITES" \
  --episodes "$EPISODES" --gpus "$gpus" --per-gpu "$PER_GPU" \
  "${extra[@]}" "${@:4}"
