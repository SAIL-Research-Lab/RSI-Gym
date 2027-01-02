# Contact-GraspNet server (capx/serving/launch_contact_graspnet_server.py).
# The server imports capx.utils.graspnet_utils, so capx goes in without its heavy deps.
# contact_graspnet's setup.py imports numpy at build time: install it first and build
# that one package against this env (no isolated build env).
uvpip torch==2.8.0 torchvision==0.23.0 numpy "setuptools<80" wheel
uvpip --no-build-isolation \
  --config-setting editable_mode=compat -e "$CAPX/capx/third_party/contact_graspnet_pytorch"
uvpip -e "$CAPX" --no-deps
uvpip fastapi uvicorn tyro pydantic pyyaml viser open3d trimesh pyrender scipy \
  opencv-python-headless pillow requests
