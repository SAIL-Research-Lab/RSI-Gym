FROM node:22-bookworm-slim AS node
FROM python:3.12-slim

COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
RUN sed -i 's|http://deb.debian.org/debian|https://mirrors.tuna.tsinghua.edu.cn/debian|g' \
    /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git procps libstdc++6 bubblewrap socat && rm -rf /var/lib/apt/lists/*
RUN npm install -g @anthropic-ai/claude-code@2.1.308 @openai/codex@0.177.1
COPY requirements.txt /opt/physical-rsi/requirements.txt
RUN pip install --no-cache-dir -r /opt/physical-rsi/requirements.txt numpy pillow

# Ship code only: never copy configs, run.bash, credentials or the host repository.
COPY clients/ /opt/physical-rsi/clients/
COPY adapters/ /opt/physical-rsi/adapters/
COPY evaluation.py /opt/physical-rsi/evaluation.py
COPY execution/ /opt/physical-rsi/execution/
COPY services/__init__.py /opt/physical-rsi/services/__init__.py
COPY services/common/ /opt/physical-rsi/services/common/
COPY services/tooling/ /opt/physical-rsi/services/tooling/
COPY services/robot_server/__init__.py /opt/physical-rsi/services/robot_server/__init__.py
COPY services/robot_server/type.py /opt/physical-rsi/services/robot_server/type.py
COPY services/robot_server/backends/ /opt/physical-rsi/services/robot_server/backends/
RUN find /opt/physical-rsi -type d -name __pycache__ -prune -exec rm -rf {} +
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
CMD ["sleep", "infinity"]
