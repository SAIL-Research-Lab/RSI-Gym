ARG NODE_IMAGE=node:22-bookworm-slim
FROM ${NODE_IMAGE} AS claude
ARG CLAUDE_VERSION=2.1.308
RUN npm install --global "@anthropic-ai/claude-code@${CLAUDE_VERSION}"

FROM embodiedevo-agent:latest
COPY --from=claude /usr/local/lib/node_modules/@anthropic-ai/ /usr/local/lib/node_modules/@anthropic-ai/
RUN ln -s /usr/local/lib/node_modules/@anthropic-ai/claude-code/bin/claude.exe /usr/local/bin/claude \
    && claude --version
