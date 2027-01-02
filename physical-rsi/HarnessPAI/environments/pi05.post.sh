# pi0.5 policy server from the official openpi checkout, installed from openpi's own
# uv.lock (exported, so it lands in this micromamba env instead of openpi/.venv).
cd "$OPENPI"
GIT_LFS_SKIP_SMUDGE=1 "$UV" export --frozen --no-hashes --no-dev --no-emit-workspace -o "$PREFIX/openpi-requirements.txt"
GIT_LFS_SKIP_SMUDGE=1 uvpip -r "$PREFIX/openpi-requirements.txt"
GIT_LFS_SKIP_SMUDGE=1 uvpip --no-deps -e . -e ./packages/openpi-client
