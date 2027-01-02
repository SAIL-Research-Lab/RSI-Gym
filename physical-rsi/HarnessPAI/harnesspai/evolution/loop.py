"""Closed-loop evolution of one task.

Each round (all on the isolated candidate copy, never the code library):

  ①   Write      — Codex edits the target phase code (workspace-write); round 0 is
                   task-driven, later rounds follow the previous ③④ instruction
  ②前  Preflight  — entrypoint smoke (``python -m <pkg> --help``) + task identity;
                   round 0 adds a one-episode runtime probe. Failures go straight
                   back to the writer in the same round.
  ①.6 Probe      — re-run the (≤3) episodes that failed last round; fix until they
                   pass before paying for the full batch
  ②   Execute    — open-loop rollout of every episode × every suite
  ②.5 Diagnose   — Gemini watches the whole rollout + the task graph and reports
                   where it went wrong. This is the ONLY per-phase judgement: the
                   task code does not grade itself and no reward is derived.
  ③④  Synthesize — Codex read-only self-review → next instruction

Convergence: the complete evaluation batch succeeds under the success contract. A
reviewer saying ``CONVERGED`` cannot stop the loop while any episode fails. On
success the candidate is promoted into the code library and the run's
failure→repair pairs are distilled into the skill library.

``--dry-run`` builds the run-dir skeleton and prints the plan without calling
agents or running rollouts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from harnesspai import config, layout
from harnesspai.i18n import t
from harnesspai.agents.codex import run_codex, DEFAULT_MODEL as CODEX_MODEL
from harnesspai.code_library import promote_dir
from harnesspai.code_library.promote import promote
from harnesspai.code_library.scaffold import scaffold_missing_targets
from harnesspai.envs.registry import runtime as bench_runtime
from harnesspai.evolution.candidate import prepare_candidate_workspace
from harnesspai.evolution.contract import (
    build_success_contract,
    format_success_contract,
)
from harnesspai.evolution.diagnose.target_state import (
    diagnose_task_identity_mismatch,
    diagnose_target_mismatch,
)
from harnesspai.evolution.preflight import (
    format_identity_failure,
    validate_task_identity,
)
# All prompt text lives in prompts.py — edit wording there, not here.
from harnesspai.evolution.prompts import (
    build_codex_analyze_synth_prompt,
    build_codex_edit_prompt,
    build_video_diagnosis_section,
)
from harnesspai.evolution.transcript import TranscriptLogger
from harnesspai.execution.rollout import (
    run_rollout_batch,
    select_representative_suite,
    smoke_check_entrypoint,
    summarize_for_prompt,
)
from harnesspai.memory.skill import graph_skill as gs

MIN_EVOLUTION_ROUNDS = 5
DEFAULT_PROBE_MAX_ATTEMPTS = 20


def _run_dir_for(task: str, suite: str | None = None,
                 task_pkg: str | None = None,
                 bench: str = "libero") -> Path:
    """``runs/<bench>/<suite>/3_evolution/<name>__<ts>`` (``runs/_adhoc/`` without a
    suite). ``<name>`` prefers ``task_pkg`` (e.g. ``task0``) over a task-string slug."""
    name = task_pkg or "".join(c if c.isalnum() else "-" for c in task)[:40].strip("-") or "evolve"
    ts = time.strftime("%Y%m%d_%H%M%S")
    if suite:
        return layout.stage_dir(suite, "evolution", bench) / f"{name}__{ts}"
    return config.RUNS_DIR / "_adhoc" / f"{name}__{ts}"


def _suite_baseline_video(
    suite: str,
    base_suite: str,
    task_id: int | None,
    expert_hdf5: str | None,
) -> str | None:
    """Pick the ②.5 baseline video for a suite:
    * base suite → expert_hdf5 (LIBERO-PRO demo, rendered to a video by gemini)
    * swap/task suite → first success.mp4 from 1_capability/{kind}_test
      (load_perturb_success_video); None if the task was never successful there
      (→ ②.5 skips that suite)
    """
    is_base_suite = suite == base_suite or "_swap" not in suite and "_task" not in suite
    if is_base_suite:
        return expert_hdf5
    kind = "swap" if suite.endswith("_swap") else "task"
    if task_id is None:
        return None
    from harnesspai.evolution.prompts import load_perturb_success_video
    p = load_perturb_success_video(base_suite, task_id, kind)
    return str(p) if p else None


async def evolve(
    task: str,
    *,
    targets: list[str],
    task_module: str,
    graph: str,
    suite: str | None = None,
    task_pkg: str | None = None,
    task_name: str | None = None,
    task_id: int | None = None,
    rounds: int = 10,
    seed: int = 7,
    episode_start: int = 0,
    episode_end: int = 50,
    eval_gpus: list[int] | None = None,
    eval_parallel: int = 1,
    codex_model: str | None = CODEX_MODEL,
    run_dir: Path | None = None,
    resume_from: Path | None = None,
    dry_run: bool = False,
    skill_writeback: bool = True,
    smoke_retries: int = 2,
    probe_max_attempts: int = DEFAULT_PROBE_MAX_ATTEMPTS,
    codex_timeout: float = 1800.0,
    codex_synth_timeout: float = 1800.0,
    verbose: bool = True,
    eval_suites: list[str] | None = None,
    expert_hdf5: str | None = None,
    use_video_diagnosis: bool = True,
    vdm_model: str | None = None,
    vdm_server_url: str | None = None,
    vdm_api_key: str | None = None,
    benchmark: str | None = None,
    only_needs_code_phases: bool = False,
    vla_eval_dir: str | None = None,
    task_metadata: dict[str, dict[str, Any]] | None = None,
    run_coder=run_codex,
    coder_name: str = "Codex",
) -> dict[str, Any]:
    rollout_timeout_s = 24 * 60 * 60
    if episode_end <= episode_start:
        raise ValueError(
            f"episode range must be non-empty: [{episode_start}, {episode_end})"
        )
    if probe_max_attempts < 1:
        raise ValueError(
            f"probe_max_attempts must be >= 1, got {probe_max_attempts}"
        )
    if rounds < MIN_EVOLUTION_ROUNDS:
        print(
            f"[evolve] requested rounds={rounds}; using minimum "
            f"{MIN_EVOLUTION_ROUNDS} rounds for batch evolution",
            flush=True,
        )
        rounds = MIN_EVOLUTION_ROUNDS
    # benchmark is graph-driven: infer from the graph path unless overridden. Threaded
    # to run-dir routing, code_library promote, and skill writeback so the whole loop
    # is benchmark-agnostic (not hard-coded to LIBERO).
    bench = benchmark or gs.infer_bench(graph)
    resolved_task_name = task_name
    # rollouts run in the benchmark's own env (configs/benchmarks/<bench>.yaml)
    rt = bench_runtime(bench)

    graph_runtime = str(Path(graph).resolve())
    run_dir = Path(run_dir or _run_dir_for(task, suite, task_pkg, bench=bench)).resolve()
    resume_from = Path(resume_from).resolve() if resume_from is not None else None
    source_targets = list(targets)
    vla_scope_context: str | None = None
    if only_needs_code_phases and task_id is not None and suite and task_pkg:
        # --only-needs-code-phases: scope codex to the VLA-poor (needs_code) phases
        # only; good phases are delegated to the VLA via run_policy_phase (no code).
        # The VLA eval verdict (phase_summary.json) drives the split; reusable skills
        # for each needs_code phase are injected too. Falls back to full targets if
        # the verdict is missing or the task wasn't evaluated.
        from harnesspai.evolution.stages.capability import phase_scope as vps
        eval_dir = vla_eval_dir or str(layout.stage_dir(suite, "capability", bench) / "phase_capability")
        try:
            scope = vps.load_phase_verdicts(
                eval_dir, task_id=task_id,
                task_name=resolved_task_name or task_name)
        except FileNotFoundError as _e:
            print(f"[evolve] --only-needs-code-phases disabled: {_e}", flush=True)
            scope = None
        if scope is None:
            print(f"[evolve] --only-needs-code-phases: no VLA verdict for "
                  f"task_id={task_id} in {eval_dir}; falling back to full targets "
                  f"(codex edits all phases).", flush=True)
        else:
            _g = gs.load_graph(graph_runtime, bench=bench)
            _scoped = vps.scoped_targets(_g, suite=suite, task_pkg=task_pkg,
                                         bench=bench, scope=scope)
            if _scoped:
                source_targets = _scoped
                targets = _scoped
            vla_scope_context = vps.build_vla_scope_context(
                scope=scope, graph=_g, bench=bench)
            print(f"[evolve] --only-needs-code-phases: task={scope.task_name} "
                  f"needs_code={[p['label'] for p in scope.needs_code]} "
                  f"good={len(scope.good)} mixed={len(scope.mixed)}; "
                  f"scoped targets={len(_scoped)} (good-phase files excluded).",
                  flush=True)
    elif only_needs_code_phases:
        print(f"[evolve] --only-needs-code-phases needs --suite/--task-pkg/--task-id; "
              f"falling back to full targets.", flush=True)
    contract_suites = [
        str(name) for name in (eval_suites or ([suite] if suite else [])) if name
    ]
    success_contract = build_success_contract(
        task=task,
        graph_path=graph_runtime,
        suites=contract_suites,
        task_id=task_id,
        episode_start=episode_start,
        episode_end=episode_end,
        task_metadata=task_metadata,
    )
    suite_goals = {entry["suite"]: entry for entry in success_contract["suite_goals"]}
    success_contract_text = format_success_contract(success_contract)

    if dry_run:
        logger = TranscriptLogger(run_dir, coder_name=coder_name)
        logger.start_run(task=task, targets=source_targets, task_module=task_module,
                         graph=graph, codex_model=str(codex_model), rounds=rounds,
                         episode_start=episode_start, episode_end=episode_end,
                         eval_gpus=eval_gpus, eval_parallel=eval_parallel,
                         probe_max_attempts=probe_max_attempts,
                         resume_from=resume_from,
                         success_contract=success_contract)
        plan = (f"[dry-run] {rounds} rounds on {source_targets}:\n"
                f"  ① {coder_name} edit (workspace-write) → ②前 preflight/probe → ② rollout "
                f"→ ②.5 Gemini diagnosis → ③④ {coder_name} self-review+synthesize\n"
                f"  codex_model={codex_model or '(config.toml default)'} "
                f"vdm_model={vdm_model or config.models()['vlm']['model']}\n"
                f"  bench={bench} rollout_python={rt.python}\n"
                f"  task_module={task_module} graph={graph} seed={seed} "
                f"episodes=[{episode_start},{episode_end}) suites={contract_suites} "
                f"eval_gpus={eval_gpus or ['parent']} eval_parallel={eval_parallel} "
                f"probe_max_attempts={probe_max_attempts}\n"
                f"  run_dir={run_dir}\n  (no agents, no rollout)")
        print(plan)
        logger._transcript_lines.append(plan)
        logger.end_run(converged=False, final_hash="(dry-run)", total_cost=None)
        return {"run_dir": str(run_dir), "dry_run": True}

    candidate_root, targets, candidate_env = prepare_candidate_workspace(
        run_dir, source_targets, task_module, resume_from=resume_from,
    )
    candidate_env = {**rt.vars, **candidate_env}
    if task_id is not None:
        candidate_env["HARNESSPAI_EXPECTED_TASK_ID"] = str(task_id)
    print(f"[evolve] isolated candidate workspace: {candidate_root}", flush=True)

    if task_pkg and task_id is not None:
        created = scaffold_missing_targets(
            targets,
            task_pkg=task_pkg,
            task_id=task_id,
            graph_path=graph_runtime,
        )
        if created:
            print(
                f"[evolve] scaffolded {len(created)} independent target files for "
                f"{task_pkg}; no sibling task code was copied",
                flush=True,
            )
    logger = TranscriptLogger(run_dir, coder_name=coder_name)
    logger.start_run(task=task, targets=source_targets, working_targets=targets,
                     candidate_root=candidate_root, task_module=task_module, graph=graph,
                     codex_model=str(codex_model), rounds=rounds,
                     episode_start=episode_start, episode_end=episode_end,
                     eval_gpus=eval_gpus, eval_parallel=eval_parallel,
                     probe_max_attempts=probe_max_attempts,
                     resume_from=resume_from,
                     success_contract=success_contract)
    print(f"[evolve] success contract written: {run_dir / 'success_contract.md'}", flush=True)

    # coder 端点直连不走代理 (configs/models.yaml coder.drop_proxy_env):
    # 残留的代理变量会让 codex 的长流式请求断流, 主动清掉。
    for k in config.models()["coder"].get("drop_proxy_env") or []:
        if os.environ.get(k):
            print(t(f"[evolve] 清理代理环境变量 {k}={os.environ[k]} (coder 端点直连, 不走代理)",
                    f"[evolve] unsetting proxy variable {k}={os.environ[k]} "
                    "(the coder endpoint is reached directly, not through the proxy)"), flush=True)
            os.environ.pop(k, None)

    instruction = ""       # ④→① driver; empty on round 0 (task drives it)
    if resume_from is not None:
        prior_reports = sorted((resume_from / "runs").glob("round_*/round_report.md"))
        prior_report = prior_reports[-1] if prior_reports else None
        instruction = (
            "RESUME: Continue improving the existing candidate copied from "
            f"{resume_from}. Do not restart or rewrite the task from scratch. "
            "Inspect the current candidate code and the previous transcript."
        )
        if prior_report is not None:
            instruction += f" Read the latest prior round report at {prior_report}."
        instruction += " Fix the remaining failed episodes and preserve working behavior."
    prev_probe: tuple[str | None, list[int]] | None = None  # 上轮失败 suite+episode, 给下轮探针
    converged = False
    total_cost = 0.0

    for r in range(rounds):
        rd = logger.start_round(r)
        print(f"\n[evolve r{r}] ════════════════════════════════════════════════════", flush=True)
        print(f"[evolve r{r}] round {r}/{rounds}  "
              f"{'instruction=' + (instruction[:80] + '…' if len(instruction) > 80 else instruction) if instruction else '(round 0: task-driven)'}",
              flush=True)

        # ── ① EDIT (writer) + ②前 入口自检 — 同轮重试 ──────────────────────
        # codex 偶尔产出不完整包 (缺 __main__.py / import 链断) → `python -m` 起不来 →
        # rollout 全挂。入口烟雾测试 (`python -m ... --help`) 失败时, 同轮把 traceback
        # 喂回 writer 重写最多 smoke_retries 次, 修好才继续 rollout, 避免整轮白跑。
        smoke_failure: str | None = None
        entrypoint_ok = False
        codex_final = ""
        einfo: dict = {}
        _smoke_exit = 1
        identity_report = None
        for attempt in range(smoke_retries + 1):
            # ── ① EDIT (Codex writer) ───────────────────────────────────
            _retry_tag = f" (smoke-retry {attempt}/{smoke_retries})" if attempt else ""
            print(f"[evolve r{r}] ① {coder_name} EDIT (workspace-write, "
                  f"model={codex_model or 'config.toml'}){_retry_tag}…", flush=True)
            eprompt = build_codex_edit_prompt(
                task=task, targets=targets, diff=logger.target_diff(),
                instruction=instruction, round_i=r,
                episode_start=episode_start, episode_end=episode_end,
                graph_path=graph_runtime, suite=suite, task_pkg=task_pkg, task_name=task_name,
                task_id=task_id,
                smoke_failure=smoke_failure, smoke_attempt=attempt, smoke_max=smoke_retries,
                success_contract=success_contract_text,
                vla_scope_context=vla_scope_context)
            t0 = time.time()
            xres = await run_coder(
                eprompt, cwd=candidate_root, model=codex_model, sandbox="workspace-write",
                ephemeral=True, timeout_s=codex_timeout, verbose=verbose,
            )
            einfo = logger.log_codex_edit(r, events=xres.get("events", []),
                                          prompt=eprompt,
                                          duration=round(time.time() - t0, 1))
            codex_final = einfo.get("final_text", "") or xres.get("last_text", "")
            _dur = round(time.time() - t0, 1)
            _summary = (codex_final or "").replace("\n", " ")[:160]
            print(f"[evolve r{r}] ① {coder_name} EDIT done ({_dur}s, ok={xres.get('ok')} "
                  f"events={len(xres.get('events', []))} exit={xres.get('returncode')}) — {_summary}",
                  flush=True)
            # ① 写步失败诊断: codex 没产出 agent_message/file_change → 把 stderr + 事件类型
            # 摆出来 (run_codex 在 ok=False 时已打 stderr, 这里补事件级诊断)
            if not xres.get("ok") or not codex_final:
                _ev_types = [e.get("type", "?") for e in xres.get("events", [])]
                _err_items = [(e.get("item") or {}).get("message", "")
                              for e in xres.get("events", [])
                              if (e.get("item") or {}).get("type") == "error"]
                print(t(f"[evolve r{r}] ⚠️ ① {coder_name} 写步异常: events={_ev_types} errors={_err_items}",
                        f"[evolve r{r}] ⚠️ ① {coder_name} write step failed: events={_ev_types} "
                        f"errors={_err_items}"), flush=True)
                if xres.get("stderr"):
                    print(f"[evolve r{r}] ⚠️ {coder_name} stderr (tail):\n"
                          f"{xres['stderr'][-1500:]}", flush=True)

            # ── ②前 硬性 preflight: 入口 + task identity + task isolation ──────
            entrypoint_ok, _smoke_out, _smoke_err, _smoke_exit = smoke_check_entrypoint(
                task_module, rt.python, candidate_env, 60.0,
                cwd=candidate_root)
            identity_report = None
            if entrypoint_ok and task_id is not None:
                identity_report = validate_task_identity(
                    task_module,
                    task_id=task_id,
                    graph_path=graph_runtime,
                    python_exe=rt.python,
                    env=candidate_env,
                    cwd=candidate_root,
                )
                if not identity_report.ok:
                    entrypoint_ok = False
                    _smoke_exit = -2
                    _smoke_err = format_identity_failure(identity_report)
            # ── ②前 首 episode runtime 探针 (仅 r=0): --help 只到 argparse, 抓不到
            # run_task 体的 runtime 启动错 (scaffold 未实现 / target mismatch / TASK_ID
            # 错)。r=0 codex 刚写完, 先跑 1 个 episode 确认能进 sim, 崩了同轮喂回 writer
            # 重试, 避免 15 ep × N suite 全崩在同一个 runtime 错上白跑整轮。r>0 由 ①.6
            # PROBE (上轮失败 episode) 覆盖。探针只看"进没进 sim", 不看 task 成败。
            if entrypoint_ok and r == 0:
                _probe_suite0 = eval_suites[0] if eval_suites else suite
                print(t(f"[evolve r{r}] ②前 runtime 探针 ep{episode_start} "
                        f"(suite={_probe_suite0}, 抓 run_task 体 runtime 启动错)…",
                        f"[evolve r{r}] pre-② runtime probe ep{episode_start} "
                        f"(suite={_probe_suite0}, catches run_task startup errors)…"),
                      flush=True)
                _r0_roll = run_rollout_batch(
                    task_module, seed=seed,
                    video_out_dir=rd / "probe_r0",
                    suite=_probe_suite0, episodes=[episode_start],
                    timeout=rollout_timeout_s,
                    eval_gpus=eval_gpus, eval_parallel=eval_parallel,
                    benchmark=bench,
                    task_id=task_id, graph_path=graph_runtime,
                    env=candidate_env, cwd=candidate_root,
                    require_diagnostics=True,
                    python_exe=rt.python,
                )
                _r0_term = _r0_roll.get("termination")
                _r0_runtime_crash = (
                    _r0_term in ("entrypoint_smoke_failed",
                                 "task_identity_preflight_failed",
                                 "missing_diagnostics")
                    or (not _r0_roll.get("process_ok")
                        and _r0_roll.get("diagnostics") is None)
                )
                if _r0_runtime_crash:
                    entrypoint_ok = False
                    _smoke_exit = _r0_roll.get("exit_code", 1)
                    _smoke_err = summarize_for_prompt(_r0_roll)
                    print(t(f"[evolve r{r}] ⚠ runtime 探针崩溃 (exit={_smoke_exit}, "
                            f"termination={_r0_term}, 没进 sim): run_task 体有 runtime "
                            "启动错, 喂回 writer 重试…",
                            f"[evolve r{r}] ⚠ runtime probe crashed (exit={_smoke_exit}, "
                            f"termination={_r0_term}, never reached the sim): run_task has a "
                            "startup error; sending it back to the writer…")
                          + f"\n{(_smoke_err or '')[:500]}", flush=True)
                else:
                    print(t(f"[evolve r{r}] ✓ runtime 探针通过 (进了 sim, "
                            f"task_success={_r0_roll.get('task_success')})",
                            f"[evolve r{r}] ✓ runtime probe passed (reached the sim, "
                            f"task_success={_r0_roll.get('task_success')})"), flush=True)
            if entrypoint_ok:
                if attempt:
                    print(t(f"[evolve r{r}] ✓ preflight 通过 (retry {attempt} 修复成功)",
                            f"[evolve r{r}] ✓ preflight passed (fixed on retry {attempt})"),
                          flush=True)
                break
            smoke_failure = (_smoke_err or "").strip()[-800:]
            if attempt < smoke_retries:
                _writer_final = codex_final
                print(t(f"[evolve r{r}] ⚠ preflight 失败 (attempt {attempt}/{smoke_retries}), "
                        "喂回 writer 重试…",
                        f"[evolve r{r}] ⚠ preflight failed (attempt {attempt}/{smoke_retries}); "
                        "sending it back to the writer…")
                      + f"\n{smoke_failure[:500]}", flush=True)
                (rd / f"smoke_retry_attempt{attempt}.md").write_text(
                    f"attempt {attempt}/{smoke_retries} preflight FAILED "
                    f"(exit={_smoke_exit}):\n{smoke_failure}\n\n"
                    f"writer final text:\n{_writer_final[:2000]}",
                    encoding="utf-8")
            # else: 最后一次也失败 → 跳出循环, 走下方"跳过 rollout"路径

        # ── ①.6 PROBE: 用上轮失败 episode(≤3) 做快速反馈, 失败则写手聚焦修再探, 通过后再跑全量 ──
        # 探针不是收敛门(全量 batch 仍是唯一门); 只是让写手在跑全量前先针对上轮失败点修一轮,
        # 避免一个明显的回归点拖垮整轮全量评测。仅在 entrypoint 已通过且上轮有失败时启用。
        if entrypoint_ok and r > 0 and prev_probe is not None:
            _probe_suite, _probe_eps0 = prev_probe
            _probe_eps = list(_probe_eps0)[:3]
            for _pa in range(probe_max_attempts):
                print(f"[evolve r{r}] ①.6 PROBE (attempt {_pa + 1}/{probe_max_attempts}) "
                      f"suite={_probe_suite} episodes={_probe_eps}…", flush=True)
                _probe_roll = run_rollout_batch(
                    task_module, seed=seed, video_out_dir=rd / f"probe_{_pa}",
                    suite=_probe_suite, episodes=_probe_eps, timeout=rollout_timeout_s,
                    eval_gpus=eval_gpus, eval_parallel=eval_parallel,
                    benchmark=bench,
                    task_id=task_id, graph_path=graph_runtime,
                    env=candidate_env, cwd=candidate_root,
                    require_diagnostics=True,
                    python_exe=rt.python,
                )
                _probe_ok = bool(_probe_roll.get("success"))
                _probe_diag = summarize_for_prompt(_probe_roll)
                print(f"[evolve r{r}] ①.6 PROBE attempt {_pa + 1}/{probe_max_attempts}: ok={_probe_ok} "
                      f"exit={_probe_roll.get('exit_code')} "
                      f"— {(_probe_diag.splitlines()[0] if _probe_diag else '')[:140]}",
                      flush=True)
                if _probe_ok or _pa + 1 >= probe_max_attempts:
                    break
                # 探针失败 → 写手聚焦修一轮 (本轮 ③④ instruction + 探针诊断拼成 probe 指令)
                _probe_instruction = (
                    (instruction + "\n\n") if instruction else ""
                ) + (
                    f"PROBE FEEDBACK (quick subset check before the full batch: last round's "
                    f"failed episodes {_probe_eps} on {_probe_suite} still fail):\n{_probe_diag}\n\n"
                    "Fix the root cause that affects many episodes; do not tune for specific "
                    f"episode indices. This round's official evaluation is still the full batch "
                    f"[{episode_start},{episode_end}); the probe only samples these."
                )
                _ep = build_codex_edit_prompt(
                    task=task, targets=targets, diff=logger.target_diff(),
                    instruction=_probe_instruction, round_i=r,
                    episode_start=episode_start, episode_end=episode_end,
                    graph_path=graph_runtime, suite=suite, task_pkg=task_pkg,
                    task_name=resolved_task_name or task_name, task_id=task_id,
                    smoke_failure=None, smoke_attempt=0, smoke_max=0,
                    success_contract=success_contract_text,
                    vla_scope_context=vla_scope_context)
                _t0 = time.time()
                _xr = await run_coder(
                    _ep, cwd=candidate_root, model=codex_model,
                    sandbox="workspace-write", ephemeral=True,
                    timeout_s=codex_timeout, verbose=verbose)
                logger.log_probe_edit(r, attempt=_pa + 1, events=_xr.get("events", []),
                                      prompt=_ep, duration=round(time.time() - _t0, 1))
                # 探针修复后重做 preflight (smoke + identity); 失败则不再探针, 直接进全量 batch
                entrypoint_ok, _so, _se, _smoke_exit = smoke_check_entrypoint(
                    task_module, rt.python, candidate_env, 60.0,
                    cwd=candidate_root)
                identity_report = None
                if entrypoint_ok and task_id is not None:
                    identity_report = validate_task_identity(
                        task_module, task_id=task_id, graph_path=graph_runtime,
                        python_exe=rt.python, env=candidate_env,
                        cwd=candidate_root)
                    if not identity_report.ok:
                        entrypoint_ok = False
                        _smoke_exit = -2
                        _se = format_identity_failure(identity_report)
                if not entrypoint_ok:
                    smoke_failure = (_se or "").strip()[-800:]
                    print(t(f"[evolve r{r}] ①.6 探针修复后 preflight 失败, 跳过剩余探针, 进全量 batch",
                            f"[evolve r{r}] ①.6 preflight failed after the probe fix; skipping "
                            "the remaining probes, running the full batch")
                          + f"\n{smoke_failure[:500]}", flush=True)
                    break

        # ── ② run the evolved code ───────────────────────────────────────
        # 跨 suite 评测: eval_suites 给定时 (如 [base, swap, task]) 每轮跑全部 suite,
        # 都成功才算收敛; 首个失败 suite 驱动主诊断与媒体切片, 全成功时回退到首个 suite。

        rollout = None
        per_suite_results: list[dict] = []
        per_suite_rollouts: dict[str | None, dict[str, Any]] = {}

        if not entrypoint_ok:
            _imp_err = smoke_failure or "(no stderr)"
            identity_failed = bool(identity_report and not identity_report.ok)
            termination = (
                "task_identity_preflight_failed"
                if identity_failed else "entrypoint_smoke_failed"
            )
            print(t(f"[evolve r{r}] ⚠ preflight 同轮重试 {smoke_retries} 次均失败, "
                    "跳过 rollout — 跑了也是 0/N 全挂。",
                    f"[evolve r{r}] ⚠ preflight failed on all {smoke_retries} same-round "
                    "retries; skipping the rollout (it would fail 0/N anyway).")
                  + f"\n{_imp_err[:500]}", flush=True)
            rollout = {"ok": False, "process_ok": False, "task_success": False,
                       "exit_code": _smoke_exit, "stdout": "",
                       "stderr": _imp_err, "video_path": None,
                       "phase_frames_path": None, "phase_frames": [],
                       "diagnostics": (
                           identity_report.as_dict()
                           if identity_failed else {
                               "success": False,
                               "termination": termination,
                               "error": _imp_err,
                           }
                       ),
                       "success": False, "termination": termination,
                       "task_identity_mismatch": identity_failed,
                       "task_identity": (
                           identity_report.as_dict() if identity_failed else None
                       )}
            diagnosis = (f"rollout SKIPPED: preflight still failing after {smoke_retries} "
                         f"same-round retries.\n{_imp_err}\n"
                         "Root cause is in: the entry point, TASK_ID, graph wiring, or a "
                         "cross-task import.")
            # 跳过 ②.5, 直接到 ③④
            logger.log_eval(r, rollout_result=rollout)
            instruction = ""  # ③④ 会基于 diagnosis 产出
            # 跳到 ③④ (不走 rollout 循环)
            per_suite_results = [{"suite": suite, "success": False, "ok": False,
                                  "exit": _smoke_exit, "video": False}]
            suites_to_run = []  # 跳过 rollout 循环
        else:
            suites_to_run = eval_suites or [suite]
        all_success = True
        for sui in suites_to_run:
            vout = rd / "rollout" if sui == (eval_suites[0] if eval_suites else suite) \
                else rd / f"rollout_{sui}"
            print(f"[evolve r{r}] ② rollout suite={sui} (module={task_module} "
                  f"episodes=[{episode_start},{episode_end}) seed={seed}, "
                  f"eval_gpus={eval_gpus or ['parent']} eval_parallel={eval_parallel}, "
                  f"timeout={rollout_timeout_s}s)…", flush=True)
            r_roll = run_rollout_batch(
                task_module,
                seed=seed,
                episode_start=episode_start,
                episode_end=episode_end,
                video_out_dir=vout,
                suite=sui,
                timeout=rollout_timeout_s,
                eval_gpus=eval_gpus,
                eval_parallel=eval_parallel,
                benchmark=bench,
                task_id=task_id,
                graph_path=graph_runtime,
                env=candidate_env,
                cwd=candidate_root,
                require_diagnostics=True,
                python_exe=rt.python,
            )
            per_suite_rollouts[sui] = r_roll
            ok_s = bool(r_roll.get("success"))
            all_success = all_success and ok_s
            per_suite_results.append({"suite": sui, "success": ok_s,
                                      "process_ok": r_roll.get("process_ok", r_roll.get("ok")),
                                      "task_success": r_roll.get("task_success"),
                                      "ok": r_roll.get("ok"), "exit": r_roll.get("exit_code"),
                                      "termination": r_roll.get("termination"),
                                      "episode_start": r_roll.get("episode_start"),
                                      "episode_end": r_roll.get("episode_end"),
                                      "episode_count": r_roll.get("episode_count"),
                                      "success_count": r_roll.get("success_count"),
                                      "success_rate": r_roll.get("success_rate"),
                                      "failed_episodes": r_roll.get("failed_episodes", []),
                                      "representative_episode": r_roll.get("representative_episode"),
                                      "representative_diagnostics": r_roll.get("diagnostics"),
                                      "eval_gpus": r_roll.get("eval_gpus", []),
                                      "eval_parallel": r_roll.get("eval_parallel", 1),
                                      "video": bool(r_roll.get("video_path"))})
            print(f"[evolve r{r}] ② rollout suite={sui} done: ok={r_roll.get('ok')} "
                  f"exit={r_roll.get('exit_code')} success={ok_s} "
                  f"video={'yes' if r_roll.get('video_path') else 'no'}", flush=True)
        if per_suite_rollouts:
            representative_suite = select_representative_suite(
                suites_to_run,
                per_suite_rollouts,
            )
            rollout = per_suite_rollouts[representative_suite]
            rollout["representative_suite"] = representative_suite
        # rollout 可能为 None (只当 suites_to_run 空, 不会发生); 兜底
        if rollout is None:
            rollout = {"ok": False, "exit_code": -1, "success": False, "stderr": "",
                       "video_path": None, "phase_frames_path": None, "phase_frames": [],
                       "diagnostics": {}}
        # 跨 suite 汇总: 把 per-suite 结果塞进 diagnosis, success = 全 suite 过
        all_success = bool(per_suite_results) and all(
            bool(item.get("success")) for item in per_suite_results
        )
        rollout["per_suite"] = per_suite_results
        rollout["process_ok"] = all(
            bool(item.get("process_ok")) for item in per_suite_results
        )
        rollout["task_success"] = all_success
        rollout["success"] = all_success
        print(f"[evolve r{r}] " + t("② 跨 suite 汇总: ", "② across suites: ")
              + " ".join(f"{s['suite']}={'✓' if s['success'] else '✗'}" for s in per_suite_results)
              + f" → overall success={rollout['success']}", flush=True)

        # ── 探针回路: 用本轮首个失败 suite 的失败 episode 给下轮做探针 ──
        # (全成功 → None, 下轮不探针; 无 failed_episodes 如 preflight 挂 → None)
        if not all_success:
            _fail = next((s for s in per_suite_results if not s.get("success")), None)
            if _fail is not None and _fail.get("failed_episodes"):
                prev_probe = (_fail["suite"], list(_fail["failed_episodes"]))
            else:
                prev_probe = None
        else:
            prev_probe = None

        diagnosis = summarize_for_prompt(rollout)
        if rollout.get("termination") == "entrypoint_smoke_failed":
            diagnosis += (f"\n\nENTRYPOINT SMOKE FAILED: {smoke_retries} same-round retries all "
                          f"failed (`python -m {task_module} --help` does not start) — the package "
                          "written in ① has an incomplete entry point; the next round must fix it "
                          "first (missing __main__.py / broken import chain / missing run_task).")
        structured_sections: list[str] = []
        target_mismatch = False
        task_identity_mismatch = False
        if task_id is not None:
            for sui, suite_rollout in per_suite_rollouts.items():
                if not sui:
                    continue
                identity_diagnostics = suite_rollout.get("task_identity") or suite_rollout.get(
                    "diagnostics"
                )
                identity_warning = diagnose_task_identity_mismatch(
                    task_id, identity_diagnostics
                )
                if identity_warning:
                    task_identity_mismatch = True
                    structured_sections.append(f"[{sui}]\n{identity_warning}")
                if bench == "libero":
                    mismatch = diagnose_target_mismatch(
                        sui, task_id, suite_rollout.get("diagnostics"), contract=suite_goals.get(sui, {})
                    )
                    if mismatch:
                        target_mismatch = True
                        structured_sections.append(mismatch)
        if structured_sections:
            diagnosis += "\n\nSTRUCTURED DIAGNOSTICS:\n" + "\n\n".join(structured_sections)
        if target_mismatch:
            rollout["target_mismatch"] = True
            rollout["success"] = False
            diagnosis += "\n\nHARD GATE: target mismatch makes this round non-converged."
        if task_identity_mismatch:
            rollout["task_identity_mismatch"] = True
            rollout["success"] = False
            diagnosis += "\n\nHARD GATE: task identity mismatch makes this round non-converged."
        logger.log_eval(r, rollout_result=rollout)

        # ── ②.5 video diagnosis (Gemini: 对照 graph 判断 rollout) ──
        # graph-grounded: render the graph as an expected state machine, understand
        # the baseline video *against that graph*, then judge the whole rollout video
        # per state node + localize the first anomaly. Gemini judges the video; no reward. Per-suite:
        #   base suite → expert_hdf5 + 0_expert
        #   swap/task  → 1_capability 的成功 ep success.mp4 (从未成功则跳过)
        video_diag = ""
        video_diag_error: str | None = None
        per_suite_diag: list[str] = []
        # 收集每个 suite 的 rollout 视频 (跨 suite 时 per_suite_results 已有 video 标志,
        # 但视频路径在各自 rollout dict 里; 这里从 run dir 重建)
        suite_videos: dict[str, str | None] = {}
        for sui, suite_rollout in per_suite_rollouts.items():
            suite_videos[sui] = suite_rollout.get("video_path")

        # graph loaded once here so ②.5 has it even when video diagnosis is
        # later disabled / fails.
        try:
            graph_obj = gs.load_graph(graph, bench=bench)
        except Exception as e:  # noqa: BLE001
            graph_obj = None
            print(f"[evolve] graph load failed (②.5 disabled): "
                  f"{type(e).__name__}: {e}", flush=True)

        if use_video_diagnosis:
            try:
                from harnesspai.evolution.diagnose.video import (
                    build_vdm_args, expert_description,
                    diagnose_rollout_vs_graph, graph_expectations_text)
                vdm = build_vdm_args(vdm_model or config.models()["vlm"]["model"],
                                     vdm_server_url, vdm_api_key)
                graph_text = graph_expectations_text(graph_obj)
                for sui in suites_to_run:
                    rvideo = suite_videos.get(sui)
                    if not rvideo:
                        per_suite_diag.append(f"[{sui}] no rollout video; ②.5 skipped")
                        continue
                    baseline = _suite_baseline_video(sui, suite, task_id, expert_hdf5)
                    if not baseline:
                        per_suite_diag.append(
                            f"[{sui}] no successful baseline video (this task never succeeded "
                            "on swap/task); ②.5 skipped")
                        print(t(f"[evolve r{r}] ②.5 suite={sui}: 跳过 (无基准视频)",
                                f"[evolve r{r}] ②.5 suite={sui}: skipped (no baseline video)"),
                              flush=True)
                        continue
                    _base = 'expert_hdf5' if sui == suite else 'success.mp4'
                    print(t(f"[evolve r{r}] ②.5 suite={sui} 诊断中 (baseline={_base})…",
                            f"[evolve r{r}] ②.5 suite={sui} diagnosing (baseline={_base})…"),
                          flush=True)
                    exp_desc = expert_description(vdm, baseline, graph_text)
                    # base suite 才拼 0_expert (swap/task 用成功 ep 视频, 无人写理解)
                    if sui == suite and task_id is not None:
                        from harnesspai.evolution.prompts import load_expert_understand
                        eu = load_expert_understand(sui, task_id)
                        if eu:
                            exp_desc = (exp_desc + "\n\n" if exp_desc else "") + (
                                "EXPERT UNDERSTANDING (0_expert, per node):\n" + eu)
                    logger.log_expert_description(sui, exp_desc)
                    sui_diag = diagnose_rollout_vs_graph(
                        vdm, task=task, graph_text=graph_text,
                        expert_desc=exp_desc, whole_rollout_path=rvideo)
                    logger.log_suite_video_diagnosis(r, sui, sui_diag)
                    print(f"[evolve r{r}] ②.5 suite={sui}: done", flush=True)
                    per_suite_diag.append(f"[{sui}]\n{sui_diag}")
                    # base suite 的诊断作为主 video_diag (video_diagnosis.md)
                    if sui == suite:
                        video_diag = sui_diag
            except Exception as e:  # noqa: BLE001
                video_diag_error = f"{type(e).__name__}: {e}"
                print(f"[evolve] video diagnosis failed: {video_diag_error}", flush=True)
        # land the ②.5 outcome as three-state run_meta fields (mirrors skill
        # writeback): a silent gemini 401 (empty API_KEY) used to be caught here,
        # merely print()ed to stdout, and left video_diag="" — indistinguishable
        # from "disabled" in run_meta / round_report.
        if not use_video_diagnosis:
            logger.log_video_diag_outcome(r, status="disabled")
        elif video_diag_error:
            logger.log_video_diag_outcome(r, status="failed", error=video_diag_error)
        elif video_diag:
            logger.log_video_diag_outcome(r, status="ok")
        else:
            logger.log_video_diag_outcome(r, status="skipped")
        if video_diag:
            logger.log_video_diagnosis(r, video_diag)
            diagnosis += build_video_diagnosis_section(video_diag)
        # 把跨 suite ②.5 汇总拼进 diagnosis (③④ 能看到每个 suite 的诊断)
        if len(per_suite_diag) > 1:
            diagnosis += "\n\nPER-SUITE ②.5 VIDEO DIAGNOSIS (base + swap + task):\n" + "\n".join(per_suite_diag)

        # early exit: evolved code already succeeds → no need to analyze/plan
        if rollout.get("success"):
            converged = True
            print(f"[evolve r{r}] ✓ rollout SUCCEEDED — early exit (promote + skill writeback)", flush=True)
            # 验证后才入库: promote the validated candidate into code_library.
            promoted: list[str] = []
            if suite and task_pkg:
                dest = promote_dir(bench, gs._code_suite_dirname(suite), task_pkg)
                promoted = promote(targets, dest)
                print(f"[evolve r{r}]   promoted {len(promoted)} files → {dest}", flush=True)
            logger.mark_promoted(promoted)
            logger._flush_transcript()
            (run_dir / "final" / "diff.md").write_text(
                logger.target_diff(), encoding="utf-8")
            # 收敛后再调一次 agent 总结,把这次演化的问题→修复沉淀成 skill 卡片落库
            # (只在验证通过后,呼应 "验证后才入库"; 失败不写)
            if skill_writeback and suite:
                # task_name is now source-task provenance (skill library is cross-task:
                # graphs/<archetype>/nodes/<phase>/ shared by same-chain tasks), not a dir key
                sk_task_name = task_name or task_pkg or Path(graph).stem
                print(t(f"[evolve r{r}]   skill writeback ({coder_name} 总结)…",
                        f"[evolve r{r}]   skill writeback ({coder_name} summary)…"), flush=True)
                try:
                    from harnesspai.memory.skill.writeback import write_skills
                    sk = await write_skills(
                        suite=suite, task_name=sk_task_name, graph_path=graph_runtime,
                        run_dir=run_dir, targets=source_targets, promoted=promoted,
                        codex_model=codex_model, bench=bench, run_coder=run_coder)
                    logger.mark_skills_written(
                        written=sk.get("written", []), ok=bool(sk.get("ok")),
                        error=sk.get("error"))
                    print(f"[evolve r{r}]   skill writeback ok={sk.get('ok')} "
                          f"→ {sk.get('skill_dir')} "
                          f"({len(sk.get('written', []))} files"
                          + (f", err={sk['error']}" if sk.get("error") else "") + ")", flush=True)
                except Exception as e:  # noqa: BLE001
                    # write_skills itself never raises, but guard the call site so a
                    # surprise error still lands on disk (3-state: [] + ok=False + error)
                    logger.mark_skills_written(written=[], ok=False,
                                               error=f"{type(e).__name__}: {e}")
                    print(f"[evolve r{r}]   skill writeback failed: {e}", flush=True)
            logger.end_round(r, converged=True,
                             hash_after=logger.target_hash())
            logger._flush_transcript()
            break

        # ── ③④ ANALYZE + SYNTHESIZE (read-only → next-round instruction) ──
        round_diff = (rd / "diff.md").read_text(encoding="utf-8") if (rd / "diff.md").is_file() else ""
        print(f"[evolve r{r}] ③④ {coder_name} self-review+synthesize (read-only)…", flush=True)
        xprompt = build_codex_analyze_synth_prompt(
            task=task, targets=targets, diagnosis=diagnosis,
            round_diff=round_diff, round_i=r,
            success_contract=success_contract_text)
        t0 = time.time()
        xres = await run_coder(
            xprompt, cwd=candidate_root, model=codex_model, sandbox="read-only",
            ephemeral=True, timeout_s=codex_synth_timeout, verbose=verbose,
        )
        xinfo = logger.log_codex_analysis(r, events=xres.get("events", []), prompt=xprompt,
                                          duration=round(time.time() - t0, 1))
        instruction = xinfo.get("final_text", "") or xres.get("last_text", "")
        _adur = round(time.time() - t0, 1)
        _asum = (instruction or "").replace("\n", " ")[:200]
        print(f"[evolve r{r}] ③④ done ({_adur}s) — next instruction: {_asum}", flush=True)

        # ── 人读报告: 把本轮 结果/根因/Codex分析接入/依据/下一步/diff 汇成一处 ──
        logger.write_round_report(
            r, rollout_result=rollout, codex_final_text=instruction,
            video_diag=video_diag,
            codex_duration=_adur,
            video_diag_enabled=use_video_diagnosis, video_diag_error=video_diag_error)

        # ── convergence bookkeeping ──────────────────────────────────────
        h = logger.target_hash()
        reviewer_converged = "CONVERGED" in (instruction or "").upper()
        converged = False
        logger.end_round(r, converged=False, hash_after=h)
        logger._flush_transcript()
        if reviewer_converged:
            instruction = (
                (instruction + "\n\n") if instruction else ""
            ) + (
                "OVERRIDE: the episode batch is not converged. Continue editing until "
                f"every episode in [{episode_start}, {episode_end}) succeeds; do not stop "
                "on reviewer CONVERGED while failed episodes remain."
            )
            print(
                f"[evolve r{r}] reviewer said CONVERGED, but batch is incomplete; "
                "continuing",
                flush=True,
            )

    print(f"\n[evolve] DONE: converged={converged} rounds_run={r+1 if not converged else r} "
          f"total_cost={total_cost}", flush=True)
    print(f"[evolve] run dir: {run_dir}", flush=True)
    print(t("[evolve] 看: transcript.md (故事线) · run_meta.json (元数据) · "
            f"runs/round_NNN/codex_edit.md (每轮 {coder_name} 写了啥) · final/diff.md (最终代码差)",
            "[evolve] see: transcript.md (story line) · run_meta.json (metadata) · "
            f"runs/round_NNN/codex_edit.md (what {coder_name} wrote each round) · "
            "final/diff.md (final code diff)"), flush=True)
    logger.end_run(converged=converged,
                   final_hash=logger.target_hash(),
                   total_cost=total_cost)
    return {"run_dir": str(run_dir), "converged": converged, "total_cost": total_cost}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="HarnessPAI closed-loop code evolution (Codex writes, Gemini diagnoses)")
    p.add_argument("task", help="the editing/evolution goal")
    p.add_argument("--target", action="append", default=[], required=True,
                   help="canonical target file(s) copied into the isolated candidate; "
                        "formal files change only after successful rollout (repeatable)")
    p.add_argument("--task-module", required=True,
                   help="code_library task module to run, e.g. "
                        "harnesspai.code_library.libero.object.task0")
    p.add_argument("--graph", required=True, help="graph JSON (memory/graph/data/...)")
    p.add_argument("--suite", default=None,
                   help="suite id, e.g. libero_spatial / libero_10 — enables "
                        "graph+skill injection and code_library promotion")
    p.add_argument("--task-pkg", default=None,
                   help="taskN_plan package dir name (code_library dest on success)")
    p.add_argument("--task-name", default=None,
                   help="source-task provenance label written into skill cards' "
                        "source_tasks (skill library is now cross-task: "
                        "graphs/<archetype>/nodes/<phase>/, shared by same-chain tasks). "
                        "Default: task_pkg, else the graph stem")
    p.add_argument("--task-id", type=int, default=None,
                   help="numeric task id for stage artifacts "
                        "(runs/<bench>/<suite>/0_expert, 1_capability, 2_perception). "
                        "Default: parsed from --task-pkg (e.g. task0 -> 0)")
    p.add_argument("--rounds", type=int, default=10,
                   help="maximum evolution rounds (values below 5 are raised to 5); "
                        "batch success is the only early-stop condition")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--episode-start", type=int, default=0,
                   help="inclusive evaluation episode start")
    p.add_argument("--episode-end", type=int, default=50,
                   help="exclusive evaluation episode end")
    p.add_argument("--eval-gpus", default=None,
                   help="comma-separated rollout GPUs, e.g. 0,2,3,4; "
                        "when omitted, use the parent process GPU")
    p.add_argument("--eval-parallel", type=int, default=1,
                   help="parallel episodes per rollout GPU (default: 1)")
    p.add_argument("--smoke-retries", type=int, default=2,
                   help=t("入口自检(`python -m ... --help`)失败时同轮重试 writer 的次数 "
                          "(默认 2 = 首次+2 重试); 避免缺 __main__.py/import 链断白跑整轮 rollout",
                          "same-round writer retries when the entry-point smoke check "
                          "(`python -m ... --help`) fails (default 2 = first try + 2 retries); "
                          "avoids wasting a rollout round on a missing __main__.py or a broken "
                          "import chain"))
    p.add_argument("--probe-max-attempts", type=int, default=DEFAULT_PROBE_MAX_ATTEMPTS,
                   help=t(f"每个 evolution round 的失败恢复 probe rollout 最大次数 "
                          f"(默认 {DEFAULT_PROBE_MAX_ATTEMPTS}，包含首次 probe；成功后立即停止)",
                          f"max probe rollouts per evolution round to recover from failures "
                          f"(default {DEFAULT_PROBE_MAX_ATTEMPTS}, including the first probe; "
                          "stops as soon as one succeeds)"))
    p.add_argument("--codex-timeout", type=float, default=1800.0,
                   help=t("Codex 写步(① 主写 + ①.6 探针修复)的硬超时秒数 (默认 1800=30min)。"
                          "原 hardcode 600s 会强杀正在写代码的 codex, 导致 task 包写一半"
                          "(run_task 留 scaffold) → rollout 全挂。从空 scaffold 写一个 10 文件"
                          "task 包需先调研参考实现再写, 600s 经常卡在调研完准备写的节点被砍。"
                          "复杂任务可调更高, 如 --codex-timeout 3600",
                          "hard timeout in seconds for the Codex write steps (① writer + ①.6 "
                          "probe fix; default 1800 = 30 min). The old hard-coded 600 s killed "
                          "Codex mid-write, leaving a half-written package (run_task still a "
                          "scaffold) and a failed rollout; writing a 10-file package from an "
                          "empty scaffold needs research first. Raise it for complex tasks, "
                          "e.g. --codex-timeout 3600"))
    p.add_argument("--codex-synth-timeout", type=float, default=1800.0,
                   help=t("Codex ③④自审综合(read-only)的硬超时秒数 "
                          "(默认 1800=30min)。太短会让 Codex 来不及"
                          "产出 Root cause / Evidence / Next change 三段 → round_report 4/5 节空、"
                          "下一轮 instruction 退化为半句。仍超时可调更高，如 "
                          "--codex-synth-timeout 3600",
                          "hard timeout in seconds for the Codex ③④ self-review (read-only; "
                          "default 1800 = 30 min). Too short and Codex cannot produce the Root "
                          "cause / Evidence / Next change sections, leaving round_report "
                          "sections 4/5 empty and a half-sentence instruction. Raise it if it "
                          "still times out, e.g. --codex-synth-timeout 3600"))
    p.add_argument("--codex-model", default=CODEX_MODEL,
                   help=t("Codex 模型 (主写手+自审; 默认走 ~/.codex/config.toml)",
                          "Codex model (writer + self-review; default: ~/.codex/config.toml)"))
    p.add_argument("--run-dir", default=None)
    p.add_argument(
        "--resume-from",
        default=None,
        help="copy an unfinished run's candidate into this new run and continue evolving",
    )
    p.add_argument("--dry-run", action="store_true",
                   help="build run dir skeleton + print plan; no agents, no rollout")
    p.add_argument("--no-skill-writeback", action="store_true",
                   help="disable the post-convergence skill_library writeback agent "
                        "(by default, a converged run distills its problem→fix skills)")
    p.add_argument(
        "-v",
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=t(
            "默认实时打印 codex agent 事件 (每步的 reasoning/command/agent_message); "
            "--no-verbose 关闭",
            "stream codex agent events live by default (each step's "
            "reasoning/command/agent_message); use --no-verbose to disable",
        ),
    )
    p.add_argument("--eval-suites", default=None,
                   help=t("每轮评测的 suite, 逗号分隔 (跨 suite 鲁棒演化, 如 "
                          "libero_object,libero_object_swap,libero_object_task; 都成功才收敛)。"
                          "默认=单 suite (由 --suite 决定)",
                          "comma-separated suites to evaluate each round (cross-suite robust "
                          "evolution, e.g. libero_object,libero_object_swap,libero_object_task; "
                          "converges only when all succeed). Default: the single --suite"))
    # ②.5 video diagnosis (Gemini: expert vs rollout)
    p.add_argument("--expert-hdf5", default=None,
                   help="LIBERO-PRO expert demo HDF5 to render the expert video "
                        "from (data/demo_N/obs/agentview_rgb). Enables ②.5.")
    p.add_argument("--no-video-diagnosis", action="store_true",
                   help="disable the ②.5 gemini video diagnosis even if "
                        "--expert-hdf5 is given")
    p.add_argument("--vdm-model", default=None,
                   help="Gemini VLM for video diagnosis (must accept video_url; "
                        "default: configs/models.yaml vlm.model)")
    p.add_argument("--vdm-url", default=None,
                   help="VDM gateway URL (default: configs/models.yaml vlm.url)")
    p.add_argument("--vdm-key", default=None, help="VDM gateway api key")
    p.add_argument("--benchmark", default=None,
                   help="benchmark key (libero/robosuite) selecting the graph/skill/code "
                        "library roots, run-dir routing and the rollout env. Default: "
                        "inferred from --graph path (memory/graph/data/<bench>/).")
    p.add_argument("--only-needs-code-phases", action="store_true",
                   help=t("让 codex 只针对 VLA 做不好的环节(needs_code)改代码, 其余 good "
                          "环节交给 VLA/WAM (Planner 经 run_policy_phase 委托, 不写代码). "
                          "分环节由 VLA 能力评测 verdict (--vla-eval-dir/phase_summary.json) "
                          "数据驱动: needs_code phase → codex 写代码(并先查跨任务可复用 skill); "
                          "good phase → VLA. 无 verdict 则回退全 targets.",
                          "let Codex edit only the phases the VLA does poorly (needs_code); good "
                          "phases go to the VLA/WAM (Planner delegates via run_policy_phase, no "
                          "code). The split comes from the VLA capability verdict "
                          "(--vla-eval-dir/phase_summary.json): needs_code → Codex writes code "
                          "(checking reusable cross-task skills first); good → VLA. Without a "
                          "verdict, falls back to all targets."))
    p.add_argument("--vla-eval-dir", default=None,
                   help=t("含 phase_summary.json 的目录. "
                          "默认: runs/<bench>/<suite>/1_capability/phase_capability",
                          "directory containing phase_summary.json. "
                          "Default: runs/<bench>/<suite>/1_capability/phase_capability"))
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    # parse task_id from task_pkg (task0 -> 0) if not given explicitly
    task_id = args.task_id
    if task_id is None and args.task_pkg:
        import re
        m = re.search(r"\d+", args.task_pkg)
        if m:
            task_id = int(m.group(0))
    eval_gpus = None
    if args.eval_gpus:
        try:
            eval_gpus = [int(item.strip()) for item in args.eval_gpus.split(",") if item.strip()]
        except ValueError as exc:
            raise SystemExit(f"invalid --eval-gpus {args.eval_gpus!r}: {exc}") from exc
        if not eval_gpus:
            raise SystemExit("--eval-gpus must contain at least one GPU id")
    res = asyncio.run(evolve(
        args.task,
        targets=args.target,
        task_module=args.task_module,
        graph=args.graph,
        suite=args.suite,
        task_pkg=args.task_pkg,
        task_name=args.task_name,
        task_id=task_id,
        rounds=args.rounds,
        seed=args.seed,
        episode_start=args.episode_start,
        episode_end=args.episode_end,
        eval_gpus=eval_gpus,
        eval_parallel=args.eval_parallel,
        codex_model=args.codex_model,
        run_dir=Path(args.run_dir) if args.run_dir else None,
        resume_from=Path(args.resume_from) if args.resume_from else None,
        dry_run=args.dry_run,
        skill_writeback=not args.no_skill_writeback,
        smoke_retries=args.smoke_retries,
        probe_max_attempts=args.probe_max_attempts,
        codex_timeout=args.codex_timeout,
        codex_synth_timeout=args.codex_synth_timeout,
        verbose=args.verbose,
        eval_suites=[s.strip() for s in args.eval_suites.split(",")] if args.eval_suites else None,
        expert_hdf5=args.expert_hdf5,
        use_video_diagnosis=not args.no_video_diagnosis,
        vdm_model=args.vdm_model,
        vdm_server_url=args.vdm_url,
        vdm_api_key=args.vdm_key,
        benchmark=args.benchmark,
        only_needs_code_phases=args.only_needs_code_phases,
        vla_eval_dir=args.vla_eval_dir,
    ))
    print(f"[evolve] done: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
