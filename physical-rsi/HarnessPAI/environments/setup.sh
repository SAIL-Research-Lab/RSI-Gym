#!/usr/bin/env bash
# Create one micromamba env from environments/<name>.yml, then run <name>.post.sh.
#
#   environments/setup.sh libero          # one env
#   environments/setup.sh all             # every spec
#
# micromamba only provides python + pip; everything else is pip-installed (uv).
# HarnessPAI envs live under their own root so names like `sam3` / `molmo` never
# collide with pre-existing envs elsewhere.
#
# .post.sh scripts get: ROOT (repo), CAPX (third_party/cap-x), OPENPI, PREFIX, PY,
# and the `uvpip` helper (uv pip install into this env).
set -euo pipefail

ROOT="${HARNESSPAI_HOME:-$(cd "$(dirname "$0")/.." && pwd)}"
. "$ROOT/environments/_cfg.sh"
export MAMBA_ROOT_PREFIX="${HARNESSPAI_MAMBA_ROOT:-$(cfg_get envs mamba_root)}"
MM="$(command -v micromamba || echo "$HOME/.local/bin/micromamba")"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"

# Channel/mirror, proxy and uv settings come from configs/envs.yaml.
# Settings are local to this script (no ~/.condarc changes).
CONDA_CHANNEL="${CONDA_CHANNEL:-$(cfg_get envs conda_channel)}"
UV_CONFIG="$ROOT/$(cfg_get envs uv_config)"
export MAMBA_REPODATA_USE_SHARDS=false MAMBA_DOWNLOAD_THREADS="${MAMBA_DOWNLOAD_THREADS:-2}"
export MAMBA_REMOTE_MAX_RETRIES=10 UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-10}" UV_HTTP_TIMEOUT=300
# Hosts reached directly (build_no_proxy); PyPI / conda mirrors go through the proxy.
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$(cfg_get envs build_no_proxy)"
export no_proxy="$NO_PROXY"
MARKER=".harnesspai-env"

build() {
  local name="$1"
  local yml="$ROOT/environments/$name.yml"
  [ -f "$yml" ] || { echo "no such spec: $yml" >&2; return 1; }
  export ROOT CAPX="$ROOT/third_party/cap-x" OPENPI="$ROOT/third_party/openpi"
  export PREFIX="$MAMBA_ROOT_PREFIX/envs/$name" PY="$MAMBA_ROOT_PREFIX/envs/$name/bin/python"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-$MAMBA_ROOT_PREFIX/.uv-cache}" UV_LINK_MODE=copy
  # The proxy drops long-lived TLS connections; git fetches (pyroki, lerobot, dlimp)
  # included. Retry the whole install a few times before giving up.
  uvpip() {
    local i
    for i in 1 2 3 4; do
      "$UV" pip install --python "$PY" --config-file "$UV_CONFIG" "$@" && return 0
      echo "    [uv] attempt $i failed, retrying" >&2
      sleep $((i * 10))
    done
    return 1
  }
  export -f uvpip; export UV UV_CONFIG

  echo "==> [$name] create $PREFIX"
  # An interrupted create leaves an env without the marker; adopt it only if its
  # micromamba history shows it was created from this very spec.
  if [ -x "$PY" ] && [ ! -f "$PREFIX/$MARKER" ] \
      && grep -qF -- "-f $yml" "$PREFIX/conda-meta/history" 2>/dev/null; then
    touch "$PREFIX/$MARKER"
  fi
  if [ -x "$PY" ]; then
    [ -f "$PREFIX/$MARKER" ] || { echo "    $PREFIX exists but was not created by HarnessPAI; refusing to touch it" >&2; return 1; }
    echo "    exists, reusing (delete $PREFIX to rebuild)"
  else
    "$MM" create -y -p "$PREFIX" -f "$yml" -c "$CONDA_CHANNEL" --override-channels
    touch "$PREFIX/$MARKER"
  fi
  if [ -f "$ROOT/environments/$name.post.sh" ]; then
    echo "==> [$name] post install"
    (cd "$ROOT" && bash -euo pipefail "$ROOT/environments/$name.post.sh")
  fi
  echo "==> [$name] done"
}

if [ "${1:-}" = "all" ]; then
  for yml in "$ROOT"/environments/*.yml; do build "$(basename "$yml" .yml)"; done
else
  for name in "$@"; do build "$name"; done
fi
