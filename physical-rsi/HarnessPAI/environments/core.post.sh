# Control env: evolution loop, agents, memory. No simulator, no torch.
# capx is installed without deps: the control side only uses capx.llm / capx.utils.
uvpip -e "$CAPX" --no-deps
uvpip -e "$ROOT[agents,dev]"
