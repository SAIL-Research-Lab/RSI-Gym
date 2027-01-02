# SAM3 server (capx/serving/launch_sam3_server.py is run by path; it does not import capx).
# setuptools<80: sam3 still imports pkg_resources (removed in setuptools 80+).
uvpip torch==2.8.0 torchvision==0.23.0 "setuptools<80"
# sam3 does not declare all of its runtime imports; these match the working env.
uvpip -e "$CAPX/capx/third_party/sam3" fastapi uvicorn tyro pydantic pillow numpy \
  einops decord pycocotools psutil httpx
