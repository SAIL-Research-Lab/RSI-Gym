# RoboCasa simulator only (no HarnessPAI code targets it yet). robocasa pins numpy 2.2 /
# torch 2.7, which conflicts with capx (numpy 1.26, torch>=2.8), so capx/harnesspai are
# not installed here. Sources: third_party/robocasa + third_party/robocasa_robosuite.
# Kitchen assets (~23G) are not in git: link the downloaded dirs from the existing
# checkout instead of re-downloading (read-only; the original repo is untouched).
. "$ROOT/environments/_cfg.sh"
SRC_ASSETS="${ROBOCASA_ASSETS_SRC:-$(cfg_get envs robocasa_assets_src)}"   # configs/envs.yaml
DST_ASSETS="$ROOT/third_party/robocasa/robocasa/models/assets"
for d in "$SRC_ASSETS"/*/; do
  name="$(basename "$d")"
  [ -e "$DST_ASSETS/$name" ] || ln -s "$d" "$DST_ASSETS/$name"
done
uvpip -e "$ROOT/third_party/robocasa_robosuite" -e "$ROOT/third_party/robocasa"
mkdir -p "$PREFIX/etc/conda/activate.d"
echo 'export MUJOCO_GL="${MUJOCO_GL:-egl}"' > "$PREFIX/etc/conda/activate.d/harnesspai.sh"
