"""Attach the shared platform MCP alongside a planner's existing method tools."""
import json

from services.common.execution_scope import TOKEN_ENV


def server_config(python, env):
    """Describe one agent-local bridge; forward only its runtime connection settings."""
    names = ("PYTHONPATH", "PHYSICAL_RSI_URL", "PHYSICAL_RSI_CONTEXT", TOKEN_ENV)
    return {"command": python,
            "args": ["-m", "services.tooling.platform_mcp"],
            "env": {name: env[name] for name in names if name in env}}


def codex_overrides(config):
    """Use individual TOML keys so environment mappings need no custom serializer."""
    values = {key: config[key] for key in ("command", "args")}
    values["default_tools_approval_mode"] = "approve"
    values.update({f"env.{key}": value for key, value in config["env"].items()})
    return tuple(f"mcp_servers.platform.{key}={json.dumps(value)}" for key, value in values.items())


def attach_platform_mcp(planner, kind, config):
    """Adapt SDK launch options without replacing native tool declarations or loops."""
    if kind == "claude_code":
        build_options = planner._build_options

        def options(*args, **kwargs):
            result = build_options(*args, **kwargs)
            result.mcp_servers = {**result.mcp_servers, "platform": {"type": "stdio", **config}}
            result.allowed_tools = [*result.allowed_tools, "mcp__platform__*"]
            return result

        planner._build_options = options
    elif kind == "codex":
        build_config = planner._build_config

        def configuration(*args, **kwargs):
            result = build_config(*args, **kwargs)
            result.config_overrides = (*result.config_overrides, *codex_overrides(config))
            return result

        planner._build_config = configuration
