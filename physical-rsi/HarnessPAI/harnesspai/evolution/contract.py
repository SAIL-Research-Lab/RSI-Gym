"""Build the immutable success contract shown to evolution agents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harnesspai.evolution.diagnose.target_state import extract_target_nouns, load_task_contract
from harnesspai.memory.skill.graph_skill import infer_bench


def _load_graph(graph_path: str | Path) -> dict[str, Any]:
    try:
        return json.loads(Path(graph_path).read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return {}


def _graph_terminals(graph: dict[str, Any]) -> list[dict[str, str]]:
    terminals: list[dict[str, str]] = []
    for node in graph.get("nodes", []):
        if node.get("terminal"):
            terminals.append({
                "id": str(node.get("id", "")),
                "label": str(node.get("label", "")),
            })
    return terminals


def build_success_contract(
    *,
    task: str,
    graph_path: str | Path,
    suites: list[str],
    task_id: int | None,
    episode_start: int,
    episode_end: int,
    task_metadata: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Describe the exact hard gate that permits convergence and promotion:
    scope, goal, terminal state, and the signals that do NOT constitute success."""
    graph = _load_graph(graph_path)
    suite_names = list(dict.fromkeys(suite for suite in suites if suite))
    # LIBERO suites carry an authoritative BDDL :goal; other benchmarks fall back to
    # the environment's own success check.
    is_libero = bool(suite_names) and all(s.startswith("libero") for s in suite_names)
    benchmark = "libero" if is_libero else infer_bench(graph_path)
    suite_goals: list[dict[str, Any]] = []
    for suite in suite_names:
        runtime = {}
        if is_libero:
            if task_metadata is not None:
                runtime = task_metadata.get(suite, {})
            elif task_id is not None:
                runtime = load_task_contract(suite, task_id) or {}
        language = runtime.get("language")
        suite_goals.append({
            "suite": suite,
            "bddl_path": runtime.get("bddl_path"),
            "language": language,
            "goal": runtime.get("goal"),
            "target_nouns": extract_target_nouns(language or ""),
        })
    return {
        "version": 1,
        "task": task,
        "benchmark": benchmark,
        "graph_path": str(Path(graph_path).resolve()),
        "graph_task": graph.get("task"),
        "graph_task_name": graph.get("task_name"),
        "evaluation": {
            "suites": suite_names,
            "episode_start": episode_start,
            "episode_end": episode_end,
            "episode_count_per_suite": episode_end - episode_start,
            "require_process_ok": True,
            "require_diagnostics": True,
            "require_task_success": True,
            "allow_episode_index_mismatch": False,
        },
        "suite_goals": suite_goals,
        "graph_terminal_states": _graph_terminals(graph),
        "perception": {
            "runtime_observation_source": "current RGB/depth/intrinsics/pose observations",
            "runtime_services": ["SAM3_SERVICE_URL", "MOLMO_SERVICE_URL"],
            "optional_motion_services": ["GRASPNET_SERVICE_URL", "PYROKI_SERVICE_URL"],
        },
    }


def format_success_contract(contract: dict[str, Any]) -> str:
    """Render a concise, agent-facing version of a success contract."""
    evaluation = contract.get("evaluation") or {}
    suites = evaluation.get("suites") or []
    suite_text = ", ".join(suites) if suites else "(default suite)"
    start = evaluation.get("episode_start")
    end = evaluation.get("episode_end")
    rows = [
        "EVOLUTION SUCCESS CONTRACT (immutable; read before editing):",
        "1. HARD CONVERGENCE GATE",
        f"- Evaluate suites: {suite_text}",
        f"- Evaluate every episode in [{start}, {end}) for every listed suite.",
        "- One episode passes only when the process exits normally, diagnostics.jsonl is present, and diagnostics.success/task_success is true.",
        "- The run converges only when every requested episode in every suite passes and there is no episode-index, task-identity, graph, or runtime-target mismatch.",
        "- Exit code 0 alone, reaching a graph terminal, the task code's own phase flags, or a reviewer saying CONVERGED is not sufficient.",
        "",
        "2. AUTHORITATIVE ENVIRONMENT GOALS",
    ]
    terminals = contract.get("graph_terminal_states") or []
    terminal_text = ", ".join(
        f"{item.get('id')}:{item.get('label')}" for item in terminals
    ) or "(none declared)"
    if contract.get("benchmark") == "libero":
        rows.append(
            "- The suite-specific BDDL (:goal ...) evaluated by the environment is the final source of truth."
        )
        for item in contract.get("suite_goals") or []:
            language = item.get("language") or "(unavailable)"
            goal = item.get("goal") or "(unavailable; rely on the task instruction and environment verdict)"
            rows.append(f"- {item.get('suite')}: language={language!r}; goal={goal}")
    else:
        rows.append(
            "- Follow the benchmark's declared task goal."
        )
    rows += [
        "",
        "3. OPERATIONAL COMPLETION TARGET",
        f"- Graph terminal state(s): {terminal_text}",
        "- Implement the graph path and return phase diagnostics from the policy. Convergence uses the environment verdict in diagnostics.jsonl, supplied by the Gym adapter for Gym rollouts.",
    ]
    if contract.get("benchmark") == "libero":
        rows.append(
            "- *_task variants may intentionally have a different BDDL goal object than the base task; never hard-code the base noun as the success target."
        )
    return "\n".join(rows)


__all__ = ["build_success_contract", "format_success_contract"]
