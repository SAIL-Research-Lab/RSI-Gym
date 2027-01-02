# robosuite benchmark rollouts (robosuite 1.5.1).
# pyzmq (+ numpy-quaternion on robosuite): undeclared by capx, but importing
# capx.integrations pulls in action_model.wmd, which imports zmq.
uvpip --override "$ROOT/environments/capx-overrides.txt" \
  --constraint "$ROOT/environments/constraints/robosuite.txt" \
  -e "$CAPX[robosuite,contactgraspnet]" \
  -e "$OPENPI/packages/openpi-client" \
  -e "$ROOT[agents,dev]" \
  pyzmq numpy-quaternion
mkdir -p "$PREFIX/etc/conda/activate.d"
cat > "$PREFIX/etc/conda/activate.d/harnesspai.sh" <<SH
export LIBERO_CONFIG_PATH="$ROOT/configs/libero"
export MUJOCO_GL="\${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="\${PYOPENGL_PLATFORM:-egl}"
SH
