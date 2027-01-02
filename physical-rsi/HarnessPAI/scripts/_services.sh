#!/usr/bin/env bash
# Shared helpers for scripts/start_*.sh.
#
# Resolves the `core` env (which has harnesspai installed) and exposes:
#   hp            run a harnesspai CLI in the core env
#   pick_gpus N   ask the GPU picker for the N idlest visible GPUs (csv)
#   start SERVICE [--wait]   start one instance per selected GPU
#
# Any script may set GPU_LIST to skip auto-selection, e.g. GPU_LIST=0,2,3.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$ROOT/environments/_cfg.sh"
MAMBA_ROOT="${HARNESSPAI_MAMBA_ROOT:-$(cfg_get envs mamba_root)}"   # configs/envs.yaml
CORE_PREFIX="$MAMBA_ROOT/envs/core"
CORE_PY="$CORE_PREFIX/bin/python"
MM="$(command -v micromamba || echo "$HOME/.local/bin/micromamba")"

[ -x "$CORE_PY" ] || {
  echo "core env not found at $CORE_PREFIX" >&2
  echo "build it first: environments/setup.sh core" >&2
  exit 1
}

hp() { ( cd "$ROOT" && "$CORE_PY" -m harnesspai "$@" ); }

# pick_gpus N -> "0,2,3" (fewer than N on this host: warns and returns what exists)
pick_gpus() {
  local n="$1"
  if [ -n "${GPU_LIST:-}" ]; then
    printf '%s\n' "$GPU_LIST"
    return
  fi
  ( cd "$ROOT" && "$CORE_PY" -m harnesspai.infra.gpu --count "$n" --csv )
}

show_gpus() {
  echo "--- visible GPUs ---"
  ( cd "$ROOT" && "$CORE_PY" -m harnesspai.infra.gpu ) || true
  echo "--------------------"
}

# start SERVICE GPUS [--wait]
start() {
  local svc="$1" gpus="$2"; shift 2
  echo "[$svc] GPUs: $gpus"
  hp serve up "$svc" --gpus "$gpus" "$@"
}
