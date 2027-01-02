# Build from the repository root:
# docker build -f containers/robodojo.Dockerfile -t physical-rsi-robodojo:slim .
FROM ubuntu:22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libstdc++6 libatomic1 libgomp1 libglib2.0-0 \
    libegl1 libgl1 libglu1-mesa libvulkan1 libsm6 libice6 libxt6 libxi6 libxrandr2 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# The existing Conda environment and assets are mounted by the execution layer.
ENV ACCEPT_EULA=Y \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    PYTHONDONTWRITEBYTECODE=1

ENTRYPOINT []
CMD ["sleep", "infinity"]
