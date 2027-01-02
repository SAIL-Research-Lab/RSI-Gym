"""Codex uses the native model name. Gym selects its gateway route separately."""
import json
from pathlib import Path

from services.common.config import load_config
from services.common.telemetry import HEADER, MODEL_ROUTE_HEADER, current_context


CODEX_CONFIG = "configs/llm/codex.yaml"


def codex_settings():
    return load_config(Path(__file__).resolve().parents[2] / CODEX_CONFIG)


def codex_limits(settings=None):
    """Top-level TOML settings, also accepted one line at a time by codex -c."""
    if settings is None:
        settings = codex_settings()
    limit = settings["tool_output_token_limit"]
    # The outer code-mode call has its own 10k default even with a larger history budget.
    guidance = (
        "For long text results in Codex code mode, start the outer exec call with "
        f'// @exec: {{"max_output_tokens": {limit}}} on its own line. '
        f"Set max_output_tokens on nested exec_command calls as needed, up to {limit}. "
        "Keep required instruction files in separate chunks and check for truncation."
    )
    return (f'model_context_window = {settings["model_context_window"]}\n'
            f'tool_output_token_limit = {limit}\n'
            f'developer_instructions = {json.dumps(guidance)}\n')


def codex_headers(route):
    """Inline TOML shared by Codex CLI and SDK provider configurations."""
    context = current_context()
    context.pop("request_id", None)
    return (f'{{"{HEADER}" = {json.dumps(json.dumps(context))}, '
            f'"{MODEL_ROUTE_HEADER}" = {json.dumps(route)}}}')
