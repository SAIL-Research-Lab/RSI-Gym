# Keep the platform runtime from the same common image. The actual method
# source is supplied by the per-experiment workspace at execution time.
ARG BASE_IMAGE=physical-rsi-agent:local
FROM ${BASE_IMAGE}
RUN --mount=type=bind,source=physical-rsi/HarnessPAI/pyproject.toml,target=/tmp/harnesspai.toml python - <<'PY'
import subprocess
import sys
import tomllib

with open("/tmp/harnesspai.toml", "rb") as source:
    project = tomllib.load(source)["project"]
dependencies = project["dependencies"] + project["optional-dependencies"]["agents"]
subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", *dependencies])
PY
