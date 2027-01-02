"""Run a code_library task package as a subprocess and collect its outputs.

Task packages are standalone: they build their own env, drive the sim, and write
an mp4 + ``diagnostics.jsonl`` (+ ``phase_frames.json`` via
:class:`harnesspai.execution.phase_logger.PhaseFrameLogger`) to ``--video-out``.
This runner shells out to ``python -m <task_module>`` with the benchmark env's
python (:func:`harnesspai.envs.registry.runtime`), captures stdout/stderr/exit,
and reads those artifacts back into a structured result.

NOTE: this actually runs the sim (GPU/perception services required). The
evolution loop's ``--dry-run`` mode does NOT call this.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from harnesspai.evolution.preflight import (
    format_identity_failure,
    validate_task_identity,
)
from harnesspai.infra import services


def _read_diagnostics(video_out: Path) -> dict[str, Any] | None:
    p = video_out / "diagnostics.jsonl"
    if not p.is_file():
        return None
    try:
        # diagnostics is jsonl; return the first (single-episode) record
        with p.open() as f:
            return json.loads(f.readline())
    except Exception:  # noqa: BLE001
        return None


def _find_mp4(video_out: Path) -> Path | None:
    mp4s = sorted(video_out.glob("*.mp4"))
    return mp4s[0] if mp4s else None


def run_rollout(
    task_module: str,
    *,
    seed: int = 7,
    episode_start: int = 0,
    video_out_dir: str | Path,
    suite: str | None = None,
    python_exe: str | None = None,
    extra_args: list[str] | None = None,
    timeout: float = 600.0,
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
    require_diagnostics: bool = False,
) -> dict[str, Any]:
    """Run ``python -m <task_module>`` and collect outputs.

    ``suite`` (e.g. ``libero_10``) is passed through as ``--suite <suite>`` — the
    task orchestrators require it to select the BDDL suite.

    Returns process status separately from task status. ``ok`` is retained as a
    compatibility alias for ``process_ok``; ``success`` is the task result.
    """
    video_out = Path(video_out_dir)
    video_out.mkdir(parents=True, exist_ok=True)
    py = python_exe or sys.executable

    cmd = [py, "-m", task_module,
           "--seed", str(seed),
           "--episode-start", str(episode_start),
           "--video-out", str(video_out)]
    if suite:
        cmd += ["--suite", suite]
    if extra_args:
        cmd += extra_args

    print(f"[rollout] {' '.join(cmd)}", flush=True)
    child_env = None
    if env is not None:
        child_env = os.environ.copy()
        child_env.update(env)
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            env=child_env, cwd=str(cwd or Path.cwd()),
        )
        stdout, stderr, exit_code = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout or "" if isinstance(e.stdout, str) else ""
        stderr = (e.stderr or "" if isinstance(e.stderr, str) else "") + f"\n[rollout] TIMEOUT after {timeout}s"
        exit_code = -1
    # Keep the process output next to the episode's artifacts: a crash before the
    # task writes diagnostics would otherwise leave an empty episode dir.
    (video_out / "stdout.log").write_text(stdout or "", encoding="utf-8")
    (video_out / "stderr.log").write_text(stderr or "", encoding="utf-8")
    (video_out / "exit_code").write_text(f"{exit_code}\n", encoding="utf-8")

    video_path = _find_mp4(video_out)
    phase_frames_path = video_out / "phase_frames.json"
    phase_frames = []
    if phase_frames_path.is_file():
        try:
            phase_frames = json.loads(phase_frames_path.read_text()).get("phases", [])
        except Exception:  # noqa: BLE001
            pass
    diagnostics = _read_diagnostics(video_out)

    process_ok = exit_code == 0
    # Exit codes are NOT a success signal: the task packages disagree on the
    # convention (libero goal/object `return 1 if success else 0`, robosuite and
    # robocasa `return 0 if success else 1`, libero/spatial returns the success
    # count). A package that writes ``diagnostics.jsonl`` decides its own outcome
    # from that record; ``process_ok`` still reports the raw exit status.
    task_success: bool | None = None
    if diagnostics is not None:
        task_success = bool(diagnostics.get("success", False))
    elif require_diagnostics:
        task_success = False
        stderr = (
            stderr + "\n[rollout] diagnostics.jsonl is required for evolution success"
        ).strip()
    # Compatibility mode (no diagnostics expected): fall back to the exit code.
    success = task_success if task_success is not None else process_ok
    termination = (diagnostics or {}).get("termination")
    if require_diagnostics and diagnostics is None:
        termination = "missing_diagnostics"

    return {
        "ok": process_ok,
        "process_ok": process_ok,
        "task_success": task_success,
        "exit_code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
        "video_path": str(video_path) if video_path else None,
        "phase_frames_path": str(phase_frames_path) if phase_frames_path.is_file() else None,
        "phase_frames": phase_frames,
        "diagnostics": diagnostics,
        "success": success,
        "termination": termination,
    }


def smoke_check_entrypoint(task_module: str, py: str, env: dict[str, str] | None,
                           timeout: float = 60.0,
                           cwd: str | Path | None = None) -> tuple[bool, str, str, int]:
    """One-shot ``python -m <task_module> --help`` to catch entrypoint/startup
    errors BEFORE fanning out N episode subprocesses.

    This is a **strict superset** of a bare ``import <task_module>``: it runs
    ``__main__.py`` → ``from .taskN import run_task`` → ``run_task()`` →
    ``build_parser().parse_args(["--help"])``, which ``SystemExit(0)``s at
    argparse before any env build / perception / sim. So it catches, in
    sub-second: a missing ``__main__.py`` (the rollout-launch failure mode —
    ``import pkg`` does NOT execute ``__main__.py``, so a bare-import check
    misses it and 15×N episodes all crash at ``python -m`` startup),
    ``__main__.py``/``__init__.py``/``taskN.py`` import-chain breakage, a missing
    ``run_task`` symbol, and ``build_parser`` errors. Without this check, every
    episode rollout (15 ep × N suite) crashes identically at ``python -m``
    startup — slow (45 × 600 s timeouts) and misleading (trace just says
    ``0/15`` with empty episode dirs). Runs in the same python/env the rollouts
    use, so the failure is faithful. Returns ``(ok, stdout, stderr, exit_code)``.
    """
    cmd = [py, "-m", task_module, "--help"]
    child_env = None
    if env is not None:
        child_env = os.environ.copy()
        child_env.update(env)
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            env=child_env, cwd=str(cwd or Path.cwd()),
        )
        return proc.returncode == 0, proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired:
        return (False, "",
                f"[rollout] entrypoint smoke-check TIMEOUT after {timeout}s", -1)


def run_rollout_batch(
    task_module: str,
    *,
    seed: int = 7,
    episode_start: int = 50,
    episode_end: int = 65,
    video_out_dir: str | Path,
    suite: str | None = None,
    python_exe: str | None = None,
    extra_args: list[str] | None = None,
    timeout: float = 600.0,
    env: dict[str, str] | None = None,
    eval_gpus: list[int] | None = None,
    eval_parallel: int = 1,
    benchmark: str | None = None,
    task_id: int | None = None,
    graph_path: str | Path | None = None,
    episodes: list[int] | None = None,
    cwd: str | Path | None = None,
    require_diagnostics: bool = False,
) -> dict[str, Any]:
    """Evaluate a batch of episodes.

    By default every episode in ``[episode_start, episode_end)`` is run, mirroring
    the reference LIBERO evaluators: each episode gets its own output directory and
    the batch succeeds only when every episode succeeds. Pass ``episodes`` to run an
    explicit subset instead (used by the probe loop, which re-runs only the previous
    round's failing episodes); the range is then ignored. When ``eval_gpus`` is
    provided, jobs are assigned round-robin to those GPUs and inherit the reference
    evaluator's per-GPU SAM3/Molmo service ports (configs/services.yaml). When
    ``task_id`` and
    ``graph_path`` are supplied, identity and task-package isolation are validated
    before the entrypoint smoke check or any episode fan-out. The first failed
    episode is exposed as the representative rollout for media diagnosis; all
    episode results remain available to the agents.
    """
    if episodes is None:
        if episode_end <= episode_start:
            raise ValueError(
                f"episode range must be non-empty: [{episode_start}, {episode_end})"
            )
        episodes = list(range(episode_start, episode_end))
    else:
        episodes = list(episodes)
        if not episodes:
            raise ValueError("explicit episodes list must be non-empty")
    if eval_parallel < 1:
        raise ValueError(f"eval_parallel must be >= 1, got {eval_parallel}")
    root = Path(video_out_dir)
    root.mkdir(parents=True, exist_ok=True)
    gpus = list(eval_gpus or [])

    def worker_env(gpu: int | None) -> dict[str, str] | None:
        configured = dict(env or {})
        if gpu is not None:
            configured.update({
                "CUDA_VISIBLE_DEVICES": str(gpu),
                "MUJOCO_EGL_DEVICE_ID": str(gpu),
                "SAM3_SERVICE_URL": services.endpoint("sam3", gpu),
                "MOLMO_SERVICE_URL": services.endpoint("molmo", gpu) + "/v1",
            })
        if task_id is not None:
            configured["HARNESSPAI_EXPECTED_TASK_ID"] = str(task_id)
        return configured or None

    if gpus:
        worker_specs = [(gpu, slot) for slot in range(eval_parallel) for gpu in gpus]
    else:
        worker_specs = [(None, slot) for slot in range(eval_parallel)]

    first_gpu, _ = worker_specs[0]
    preflight_env = worker_env(first_gpu)
    if task_id is not None:
        if graph_path is None:
            preflight_error = "task identity preflight requires graph_path"
            preflight_report = None
        else:
            preflight_report = validate_task_identity(
                task_module,
                task_id=task_id,
                graph_path=graph_path,
                python_exe=python_exe,
                env=preflight_env,
                cwd=cwd,
            )
            preflight_error = "" if preflight_report.ok else format_identity_failure(
                preflight_report
            )
        if preflight_error:
            print(preflight_error, flush=True)
            return {
                "ok": False,
                "process_ok": False,
                "task_success": False,
                "success": False,
                "exit_code": -2,
                "stdout": "",
                "stderr": preflight_error,
                "video_path": None,
                "phase_frames_path": None,
                "phase_frames": [],
                "diagnostics": preflight_report.as_dict() if preflight_report else None,
                "termination": "task_identity_preflight_failed",
                "representative_episode": None,
                "episode_start": episode_start,
                "episode_end": episode_end,
                "episode_count": len(episodes),
                "success_count": 0,
                "success_rate": 0.0,
                "failed_episodes": list(episodes),
                "episode_index_mismatches": [],
                "eval_gpus": gpus,
                "eval_parallel": eval_parallel,
                "episode_results": [],
                "task_identity_mismatch": True,
                "task_identity": preflight_report.as_dict() if preflight_report else None,
            }

    # ── 入口烟雾检查: fan-out 前先 `python -m <task_module> --help` 一次 ──
    # 入口起不来 (缺 __main__.py / import 链断 / 缺 run_task) → 整批直接判失败,
    # 把 traceback 透传进 stderr/trace, 秒级返回; 不再白白拉起 15×N 个子进程各自
    # 崩在同一个 `python -m` 启动错上。用与 episode 相同的 python/env, 保证失败可信。
    _smoke_env = preflight_env
    smoke_ok, smoke_out, smoke_err, smoke_exit = smoke_check_entrypoint(
        task_module, python_exe or sys.executable, _smoke_env,
        cwd=cwd,
    )
    if not smoke_ok:
        smoke_msg = (
            f"[rollout] entrypoint smoke-check FAILED for '{task_module}' "
            f"(exit={smoke_exit}); skipping {len(episodes)} episode rollout(s). "
            f"Fix the entrypoint (`python -m ... --help`) before re-running.\n\n{smoke_err}"
        )
        print(smoke_msg, flush=True)
        return {
            "ok": False,
            "process_ok": False,
            "task_success": False,
            "success": False,
            "exit_code": smoke_exit,
            "stdout": smoke_out,
            "stderr": smoke_msg,
            "video_path": None,
            "phase_frames_path": None,
            "phase_frames": [],
            "diagnostics": None,
            "termination": "entrypoint_smoke_failed",
            "representative_episode": None,
            "episode_start": episode_start,
            "episode_end": episode_end,
            "episode_count": len(episodes),
            "success_count": 0,
            "success_rate": 0.0,
            "failed_episodes": list(episodes),
            "episode_index_mismatches": [],
            "eval_gpus": gpus,
            "eval_parallel": eval_parallel,
            "episode_results": [],
            "smoke_failed": True,
            "smoke_traceback": smoke_err,
        }

    def run_one(episode: int, gpu: int | None, slot: int) -> dict[str, Any]:
        episode_dir = root / f"ep{episode:03d}"
        episode_env = worker_env(gpu)
        episode_args = list(extra_args or [])
        result = run_rollout(
            task_module,
            seed=seed,
            episode_start=episode,
            video_out_dir=episode_dir,
            suite=suite,
            python_exe=python_exe,
            extra_args=episode_args,
            timeout=timeout,
            env=episode_env,
            cwd=cwd,
            require_diagnostics=require_diagnostics,
        )
        result = dict(result)
        result["episode"] = episode
        result["gpu"] = gpu
        result["worker_slot"] = slot
        result["video_out_dir"] = str(episode_dir)
        diag = result.get("diagnostics") or {}
        requested_episode = diag.get("requested_episode")
        resolved_episode = diag.get("episode")
        if requested_episode is not None and resolved_episode is not None:
            result["episode_index_mismatch"] = (
                int(requested_episode) != episode or int(resolved_episode) != episode
            )
        return result

    episode_results: list[dict[str, Any]] = []
    active_specs = worker_specs[: min(len(episodes), len(worker_specs))]
    worker_jobs: list[list[int]] = [[] for _ in active_specs]
    for index, episode in enumerate(episodes):
        worker_jobs[index % len(active_specs)].append(episode)

    def run_worker(spec: tuple[int | None, int], jobs: list[int]) -> list[dict[str, Any]]:
        gpu, slot = spec
        return [run_one(episode, gpu, slot) for episode in jobs]

    if len(active_specs) > 1:
        with ThreadPoolExecutor(max_workers=len(active_specs)) as executor:
            futures = [
                executor.submit(run_worker, spec, jobs)
                for spec, jobs in zip(active_specs, worker_jobs, strict=True)
            ]
            for future in as_completed(futures):
                episode_results.extend(future.result())
        episode_results.sort(key=lambda item: item["episode"])
    else:
        episode_results = run_worker(active_specs[0], worker_jobs[0])

    failed = [item for item in episode_results if not item.get("success")]
    representative = (failed or episode_results)[0]
    successes = sum(bool(item.get("success")) for item in episode_results)
    process_ok = all(bool(item.get("process_ok", item.get("ok"))) for item in episode_results)
    index_mismatches = [
        {
            "episode": item["episode"],
            "requested_episode": (item.get("diagnostics") or {}).get("requested_episode"),
            "resolved_episode": (item.get("diagnostics") or {}).get("episode"),
        }
        for item in episode_results
        if item.get("episode_index_mismatch")
    ]
    task_success = successes == len(episode_results) and not index_mismatches
    stderr_parts = []
    for item in episode_results:
        stderr = (item.get("stderr") or "").strip()
        if stderr:
            stderr_parts.append(f"[ep{item['episode']}]\n{stderr}")
    return {
        "ok": process_ok,
        "process_ok": process_ok,
        "task_success": task_success,
        "success": task_success,
        "exit_code": representative.get("exit_code", -1),
        "stdout": "\n".join(item.get("stdout", "") or "" for item in episode_results),
        "stderr": "\n".join(stderr_parts),
        "video_path": representative.get("video_path"),
        "phase_frames_path": representative.get("phase_frames_path"),
        "phase_frames": representative.get("phase_frames", []),
        "diagnostics": representative.get("diagnostics"),
        "termination": representative.get("termination"),
        "representative_episode": representative.get("episode"),
        "episode_start": episode_start,
        "episode_end": episode_end,
        "episode_count": len(episode_results),
        "success_count": successes,
        "success_rate": successes / len(episode_results),
        "failed_episodes": [item["episode"] for item in failed],
        "episode_index_mismatches": index_mismatches,
        "eval_gpus": gpus,
        "eval_parallel": eval_parallel,
        "episode_results": episode_results,
    }


def select_representative_suite(
    suites: list[str | None],
    per_suite_rollouts: dict[str | None, dict[str, Any]],
) -> str | None:
    """Select the first failed suite, falling back to the first evaluated suite."""
    for suite in suites:
        rollout = per_suite_rollouts.get(suite)
        if rollout is not None and not rollout.get("success"):
            return suite
    return suites[0] if suites else None


def summarize_for_prompt(result: dict[str, Any]) -> str:
    """Render a rollout result into a compact diagnosis string for the next
    evolution round's feedback prompt."""

    def compact_diagnostics(diagnostics: dict[str, Any] | None) -> str:
        if not isinstance(diagnostics, dict):
            return ""
        parts: list[str] = []
        for key in ("termination", "success", "target", "landmark"):
            if key in diagnostics:
                parts.append(f"{key}={diagnostics[key]!r}")
        for phase in ("approach", "grasp", "lift", "transport", "release"):
            value = diagnostics.get(phase)
            if value is None:
                continue
            encoded = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            parts.append(f"{phase}={encoded}")
        return "; ".join(parts)

    lines = []
    lines.append(
        f"rollout process_ok={result.get('process_ok', result.get('ok'))} "
        f"exit={result['exit_code']} task_success={result.get('task_success')} "
        f"success={result['success']}"
    )
    diag = result.get("diagnostics") or {}
    if result.get("task_identity_mismatch"):
        lines.append("TASK IDENTITY PREFLIGHT: hard blocker; rollout was not started")
    identity = result.get("task_identity")
    if isinstance(identity, dict):
        lines.append(
            "task identity: "
            f"expected={identity.get('expected_task_id')} "
            f"graph={identity.get('graph_task_id')} "
            f"runtime={identity.get('module_task_id')}"
        )
        for error in identity.get("errors", [])[:4]:
            lines.append(f"task identity error: {error}")
    if diag:
        if diag.get("termination"):
            lines.append(f"termination: {diag['termination']}")
        if diag.get("error"):
            lines.append(f"error: {str(diag['error'])[:300]}")
        appr = diag.get("approach")
        if isinstance(appr, dict):
            lines.append(f"approach: {appr}")
    episode_results = result.get("episode_results") or []
    if episode_results:
        lines.append(
            f"episodes [{result.get('episode_start')}:{result.get('episode_end')}) "
            f"success={result.get('success_count')}/{result.get('episode_count')} "
            f"rate={result.get('success_rate', 0.0):.3f} "
            f"failed={result.get('failed_episodes', [])} "
            f"index_mismatch={result.get('episode_index_mismatches', [])}"
        )
        lines.append(
            "episode outcomes: "
            + ", ".join(
                f"ep{item['episode']}={'ok' if item.get('success') else 'FAIL'}"
                f"@gpu{item.get('gpu') if item.get('gpu') is not None else '-'}"
                for item in episode_results
            )
        )
    per_suite = result.get("per_suite") or []
    if per_suite:
        lines.append("PER-SUITE ROLLOUT RESULTS:")
        has_success = any(bool(item.get("success")) for item in per_suite)
        has_failure = any(not bool(item.get("success")) for item in per_suite)
        for item in per_suite:
            suite = item.get("suite") or "(default)"
            count = f"{item.get('success_count')}/{item.get('episode_count')}"
            representative_episode = item.get("representative_episode")
            representative_label = (
                f"ep{representative_episode}"
                if representative_episode is not None
                else "-"
            )
            lines.append(
                f"- {suite}: success={bool(item.get('success'))} "
                f"process_ok={item.get('process_ok')} "
                f"task_success={item.get('task_success')} "
                f"episodes={count} failed={item.get('failed_episodes', [])} "
                f"termination={item.get('termination') or '-'} "
                f"representative={representative_label}"
            )
            if not item.get("success"):
                representative_diagnostics = (
                    item.get("representative_diagnostics") or item.get("diagnostics")
                )
                diagnostic_text = compact_diagnostics(representative_diagnostics)
                if diagnostic_text:
                    lines.append(f"  diagnostics: {diagnostic_text}")
                transport = (
                    representative_diagnostics.get("transport")
                    if isinstance(representative_diagnostics, dict)
                    else None
                )
                if (
                    isinstance(transport, dict)
                    and transport.get("status") == "timeout"
                    and transport.get("holding") is True
                ):
                    lines.append(
                        f"  TRANSPORT TIMEOUT CANDIDATE [{suite}]: "
                        f"steps={transport.get('steps')!r} "
                        f"holding={transport.get('holding')!r} "
                        f"xy_gap={transport.get('xy_gap')!r} "
                        f"z_gap={transport.get('z_gap')!r}"
                    )
        if has_success and has_failure:
            lines.append(
                "CROSS-SUITE EVIDENCE: overall failure includes failed variant suites; "
                "diagnose those suites before changing bookkeeping or convergence logic."
            )
    pf = result.get("phase_frames") or []
    if pf:
        lines.append("phases: " + ", ".join(
            f"{p['label']}[{p.get('start')}:{p.get('end')}]" for p in pf
        ))
    stderr = (result.get("stderr") or "").strip()
    if stderr:
        lines.append("stderr (tail):\n" + "\n".join(stderr.splitlines()[-15:]))
    return "\n".join(lines)
