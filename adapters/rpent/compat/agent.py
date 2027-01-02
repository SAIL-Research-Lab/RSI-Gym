"""Native agent integration: prepared prompts, SDK settings and publishing."""
import asyncio
from dataclasses import replace
import logging
from functools import partial
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

from services.common.telemetry import HEADER, MODEL_ROUTE_HEADER, current_context
from services.common.artifacts import write_json


def prepare_prompts(workspace, benchmark):
    """Freeze the Gym-specific Libero prompt in its experiment workspace."""
    if benchmark == "robodojo":
        return
    workspace = Path(workspace)
    destination = workspace / ".physical-rsi-prompts.json"
    if not destination.exists():
        shutil.copyfile(workspace / "robots/gym/libero_prompts.json", destination)


def install_prompts(robot, workspace, platform_prompt="", benchmark_prompt="", *, benchmark=None):
    """Bind the frozen prompt bundle before native CLI rendering and session handoff."""
    from rpent.prompt.utils import Numbered
    from rpent.robots.prompt_bundle import PromptBundle

    if benchmark == "robodojo":
        from robots.robodojo import prompt_bundle

        def system(variables):
            return {**({"PLATFORM": platform_prompt} if platform_prompt else {}),
                    **prompt_bundle.system_prompt(variables)}

        robot.get_robot_spec = partial(robot.get_robot_spec, prompts=PromptBundle(
            system=system, user=prompt_bundle.user_prompt, code_system=prompt_bundle.code_system_prompt))
        return

    prepared = json.loads((Path(workspace) / ".physical-rsi-prompts.json").read_text(encoding="utf-8"))

    def system(variables):
        mode = prepared[variables["mode"]]
        notes = {key: value for key, value in (
            ("PLATFORM", platform_prompt), ("BENCHMARK", benchmark_prompt)) if value}
        return {**notes, **{key: value for key, value in mode["system"].items() if key != "OUTPUT DISCIPLINE"},
                "WORKFLOW": Numbered(mode["workflow"]),
                "OUTPUT DISCIPLINE": mode["system"]["OUTPUT DISCIPLINE"]}

    robot.get_robot_spec = partial(robot.get_robot_spec,
        prompts=PromptBundle(system=system, user=lambda variables: prepared["user"]))


def install_platform_mcp(cli, request):
    """Add the common MCP connection when the native planner creates a session."""
    from adapters.runtime.mcp import attach_platform_mcp, server_config

    kind = request["method"]["planner"]
    env = {**os.environ, "PHYSICAL_RSI_URL": request["connections"]["env"]}
    config = server_config(sys.executable, env)
    build_planner = cli.build_planner

    def build(*args, **kwargs):
        planner = build_planner(*args, **kwargs)
        attach_platform_mcp(planner, kind, config)
        return planner

    cli.build_planner = build


def configure_model(request, output):
    """Configure native SDK inputs; RPent retains ownership of model clients."""
    planner, binding = request["method"]["planner"], request["llm"]
    gateway = binding["base_url"]
    os.environ.update(ANTHROPIC_BASE_URL=gateway.removesuffix("/v1"),
        OPENAI_BASE_URL=gateway, CODEX_BASE_URL=gateway,
        ANTHROPIC_API_KEY="physical-rsi-gateway", OPENAI_API_KEY="physical-rsi-gateway",
        CODEX_API_KEY="physical-rsi-gateway")
    context = json.dumps({key: value for key, value in current_context().items() if key != "request_id"})
    if planner == "claude_code":
        custom = [line for line in os.environ.get("ANTHROPIC_CUSTOM_HEADERS", "").splitlines()
                  if line.partition(":")[0].strip().lower() != HEADER]
        os.environ["ANTHROPIC_CUSTOM_HEADERS"] = "\n".join([*custom, f"{HEADER}: {context}"])
    elif planner == "codex":
        from rpent.planner.codex import PROVIDER_ID
        from adapters.runtime.codex_config import codex_limits

        home = Path(output).parent / "codex-home"
        home.mkdir(parents=True, exist_ok=True)
        os.environ.update(CODEX_HOME=str(home), PHYSICAL_RSI_MODEL_CONTEXT=context,
                          PHYSICAL_RSI_MODEL_ROUTE=binding["model"])
        # Direct calls keep camera images separate from text in RPent tool results.
        config = codex_limits() + 'features.code_mode.direct_only_tool_namespaces = ["mcp__rpent"]\n'
        # A training reset can queue for a new worker. Let the planner bound that wait.
        timeout = request["method"].get("planner_timeout_s")
        if request.get("robot_job") is None and timeout is not None:
            config += f"mcp_servers.rpent.tool_timeout_sec = {timeout}\n"
        (home / "config.toml").write_text(
            config +
            f"[model_providers.{PROVIDER_ID}.env_http_headers]\n"
            f'{json.dumps(HEADER)} = "PHYSICAL_RSI_MODEL_CONTEXT"\n'
            f'{json.dumps(MODEL_ROUTE_HEADER)} = "PHYSICAL_RSI_MODEL_ROUTE"\n', encoding="utf-8")
    elif planner == "api":
        from httpx import TransportError
        from pydantic_ai import ModelAPIError, ModelRequestNode, UnexpectedModelBehavior
        from pydantic_ai.capabilities import Hooks
        from rpent.planner import api_loop

        original_agent = api_loop.Agent

        async def retry_request(ctx, *, node, handler):
            if not isinstance(node, ModelRequestNode):
                return await handler(node)
            history = ctx.messages.copy()
            for attempt in range(3):
                try:
                    return await handler(node)
                except (ModelAPIError, TransportError, UnexpectedModelBehavior, TypeError) as exc:
                    if isinstance(exc, TypeError):
                        if not any(frame.f_globals.get("__name__") == "pydantic_ai.models.openai"
                                   and frame.f_code.co_name == "_web_search_requests"
                                   for frame, _ in traceback.walk_tb(exc.__traceback__)):
                            raise
                        if attempt < 2:
                            delay = attempt + 1
                            logging.getLogger(__name__).warning("RPent stream retry %d/2: %s", delay, exc)
                            await asyncio.sleep(delay)
                            ctx.messages[:] = history
                            node = replace(node)
                            continue
                    write_json(output / "model-request-error.json",
                               {"type": type(exc).__name__, "message": str(exc)})
                    raise

        def create_agent(*args, **kwargs):
            settings = dict(kwargs.get("model_settings") or {})
            settings["extra_headers"] = {**settings.get("extra_headers", {}), HEADER: context}
            kwargs["model_settings"] = settings
            kwargs["capabilities"] = [*kwargs.get("capabilities", ()), Hooks(node_run=retry_request)]
            return original_agent(*args, **kwargs)

        api_loop.Agent = create_agent


def install_publishing(cli, publish, *, frozen_memory=False):
    """Save native experience before publication and enable bounded closeout."""
    from rpent.tools import ToolResult, tool

    original_toolkit, original_planner = cli.get_toolkit, cli.build_planner

    def get_toolkit(*args, **kwargs):
        toolkit = original_toolkit(*args, **kwargs)
        toolkit.closeout_timeout_s = 1800

        @tool(name="propose", readonly=True)
        def propose(summary: str) -> ToolResult:
            """Register a strategy version by freezing the workspace and queuing a separate platform evaluation.

            The response gives the candidate ID and registration status. After task success, the tool exports
            the successful recipe and, when memory is writable, merges valid drafts before freezing the workspace.

            Args:
                summary: Describe the saved strategy change the evaluation agent can use from the snapshot.
            """
            if toolkit.solved():
                toolkit.write_recipe(toolkit.recipe_tag)
                if not frozen_memory:
                    toolkit.memory.merge_memory(cell_tag=toolkit.recipe_tag,
                        run_state_dir=toolkit.output_dir, solved=True)
            return ToolResult(data=publish(summary))

        toolkit.add_tool(propose)
        return toolkit

    def build_planner(*args, **kwargs):
        planner = original_planner(*args, **kwargs)
        solve = planner.solve

        def solve_with_publishing(**options):
            if frozen_memory:
                closeout = (
                    "After the environment tools report task success, save the audit in the run output directory. "
                    "The runner exports the successful recipe there. Memory is frozen for this run. "
                    "Submit a candidate before `finish` when you have saved a strategy change "
                    "the evaluation agent can use."
                )
            else:
                closeout = (
                    "Wait for native task success before submitting a memory-based strategy with `propose`. "
                    "Save the audit and write the memory drafts before calling `propose`, then call `finish`. "
                    "`propose` exports the successful recipe and merges valid drafts before freezing the workspace."
                )
            options["system_prompt"] += (
                "\n`propose` registers a saved strategy version. The platform freezes the workspace and queues "
                "a separate evaluation to compare the candidate with earlier versions. "
                "The response gives the candidate ID and registration status. In `summary`, describe the saved "
                "strategy change the evaluation agent can use.\n"
                f"{closeout}\n"
                "Submit an intermediate candidate only when the workspace already contains a saved strategy "
                "change that the evaluation agent can use.\n"
            )
            toolkit = options["toolkit"]
            result = solve(**options)
            closeout_error = result.stats.get("closeout_error")
            if closeout_error and not result.error and toolkit.solved():
                result.finish_result = {"status": "success", "source": "environment",
                    "closeout_incomplete": True, "summary": closeout_error}
            return result

        planner.solve = solve_with_publishing
        return planner

    cli.get_toolkit, cli.build_planner = get_toolkit, build_planner
