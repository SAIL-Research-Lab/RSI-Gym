"""OpenAI Codex CLI SDK-style demo.

Codex has no official Python module — it ships as a Rust CLI (``codex``). The
programmatic interface is ``codex exec --json``, which streams JSONL events.
This module wraps that into an async helper. Codex is the only coding agent in
HarnessPAI: writer, synthesizer, graph builder and skill summarizer.

Run::

    python -m harnesspai.agents.codex "your prompt here"
    python -m harnesspai.agents.codex            # built-in self-test

Model, provider and API key come from configs/models.yaml ``coder`` (key in the
gitignored configs/local.yaml); unset values fall back to ``~/.codex/config.toml``.
Override at the CLI with ``--model`` / ``-c key=value``.

Event schema (what ``--json`` emits, one JSON object per line)::

    {"type":"thread.started","thread_id":"…"}
    {"type":"turn.started"}
    {"type":"item.completed","item":{"type":"agent_message","text":"…"}}
    {"type":"item.completed","item":{"type":"command_executed","command":"…",...}}
    {"type":"turn.completed","usage":{"input_tokens":…,"output_tokens":…}}
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from harnesspai import config

# configs/models.yaml `coder.model`; CODEX_MODEL overrides; None → ~/.codex/config.toml
DEFAULT_MODEL = (os.environ.get("CODEX_MODEL") or os.environ.get("CODEX_DEMO_MODEL")
                 or config.models()["coder"].get("model"))

# `coder.api_key` (configs/local.yaml) or CODEX_API_KEY: handed to codex through an env
# var that `coder.provider`'s env_key is pointed at. None → provider's own auth.
_CODER_CFG = config.models()["coder"]
_KEY_ENV = "HARNESSPAI_CODEX_API_KEY"


def _key_injection() -> tuple[list[str], dict[str, str] | None]:
    key = os.environ.get("CODEX_API_KEY") or _CODER_CFG.get("api_key")
    if not key:
        return [], None
    provider = _CODER_CFG["provider"]
    return ([f'model_providers.{provider}.env_key="{_KEY_ENV}"'],
            {**os.environ, _KEY_ENV: str(key)})

# 单条 argv 元素上限 = MAX_ARG_STRLEN = 128 KiB (Linux)。prompt 作为 codex exec 的
# 位置参数传入, 一旦超过这个长度 (演化 edit prompt 内联了 code-library 模板 + 每节点
# skill cards + 累积 uncommitted diff, 几轮内就会撑过 128KB), execve 直接 E2BIG
# ("Argument list too long")。超过阈值时改走 stdin: codex 在不给位置参数时从 stdin
# 读指令 (见 `codex exec --help`), 写完即 close 送达 EOF, codex 照常退出 (等同
# stdin=DEVNULL 的效果, 不会阻塞在 "additional input")。
_PROMPT_STDIN_THRESHOLD = 96_000  # bytes, 留余量在 128 KiB 之下

SELF_TEST_PROMPT = (
    "Self-test: (1) list the Python files directly under harnesspai/; "
    "(2) read the first 20 lines of harnesspai/__init__.py and quote one line; "
    "(3) write the current git branch to /tmp/codex_demo_marker.txt; "
    "(4) report in one sentence which tools you used. Keep it short."
)


def _build_cmd(
    *,
    prompt: str,
    cwd: Path,
    model: str | None,
    sandbox: str,
    config_overrides: list[str],
    output_schema: Path | None,
    add_dirs: list[str],
    ephemeral: bool,
    extra_args: list[str],
    prompt_first: bool = False,
    prompt_via_stdin: bool = False,
) -> list[str]:
    """Build the ``codex exec --json …`` argv.

    ``prompt_first`` puts the PROMPT positional before ``extra_args`` — needed
    when extra_args contains ``-i <images>`` because ``-i`` is variadic and
    would otherwise greedily consume the prompt as an image path.

    ``prompt_via_stdin`` omits the PROMPT positional entirely so the prompt is
    fed through stdin instead (caller writes it to proc.stdin then closes).
    Used when the prompt is too large for a single argv element (>128KB →
    execve E2BIG "Argument list too long"). ``prompt_first`` is ignored in
    this mode (there is no positional to place; ``-i`` images in extra_args
    attach to the stdin instructions normally).
    """
    cmd = ["codex", "exec", "--json", "--skip-git-repo-check"]
    if ephemeral:
        cmd.append("--ephemeral")
    cmd += ["-C", str(cwd)]
    cmd += ["-s", sandbox]
    if model:
        cmd += ["-m", model]
    for kv in config_overrides:
        cmd += ["-c", kv]
    for d in add_dirs:
        cmd += ["--add-dir", d]
    if output_schema:
        cmd += ["--output-schema", str(output_schema)]
    if prompt_via_stdin:
        # prompt 通过 stdin 喂入 (避免超长 prompt 触发 E2BIG); 不放位置参数。
        # prompt_first 在此模式下无意义 (没有位置参数要排)。
        cmd += extra_args
    elif prompt_first:
        cmd.append(prompt)
        cmd += extra_args
    else:
        cmd += extra_args
        cmd.append(prompt)
    return cmd


def _print_event(evt: dict[str, Any]) -> None:
    """Verbose 实时输出: 只打简洁关键事件标题, 过滤噪声 (item.started/updated 的
    raw JSON 不刷屏)。reasoning 用首行标题(像 '[reasoning] Implementing ...')。"""
    t = evt.get("type")
    if t == "thread.started":
        print(f"[thread] started id={evt.get('thread_id')}", flush=True)
    elif t == "turn.started":
        print("[turn] started", flush=True)
    elif t == "turn.completed":
        u = evt.get("usage", {}) or {}
        print(f"[turn] completed "
              f"in={u.get('input_tokens')} cached={u.get('cached_input_tokens')} "
              f"out={u.get('output_tokens')} reason={u.get('reasoning_output_tokens')}",
              flush=True)
    elif t in ("item.started", "item.completed", "item.updated"):
        item = evt.get("item", {}) or {}
        it = item.get("type")
        # reasoning: 取首行作标题 (流式增量 item.started 也打, 这样实时看到在想什么)
        if it == "reasoning":
            txt = (item.get("text", "") or "").strip()
            if not txt:
                return
            head = txt.split("\n", 1)[0][:140]
            tag = "reasoning✓" if t == "item.completed" else "reasoning…"
            print(f"[{tag}] {head}", flush=True)
        elif it == "agent_message":
            if t == "item.completed":   # started 时 text 还没满, 跳过
                print(f"[agent] {item.get('text','')}", flush=True)
        elif it == "error":
            print(f"[error] {item.get('message','')}", flush=True)
        elif it == "command_executed":
            # 只在 completed 时打 (started 时的 command 可能还没截断全)
            if t == "item.completed":
                cmd = item.get("command", "")
                # 去掉 /bin/bash -lc 外壳, 只留实际命令
                cmd = cmd.replace("/bin/bash -lc ", "").strip("'\"")
                print(f"[cmd] {cmd[:160]}", flush=True)
        elif it == "command_execution":
            if t == "item.started":
                cmd = item.get("command", "")
                cmd = cmd.replace("/bin/bash -lc ", "").strip("'\"")
                print(f"[cmd…] {cmd[:160]}", flush=True)
        elif it == "file_change":
            changes = item.get("changes", []) or []
            parts = [f"{c.get('path','?').split('/')[-1]}({c.get('kind','?')})" for c in changes]
            tag = "wrote" if t == "item.completed" else "writing…"
            print(f"[{tag}] {', '.join(parts)}", flush=True)
        elif it == "todo_list":
            if t in ("item.started", "item.updated"):
                items = item.get("items", []) or []
                done = sum(1 for i in items if i.get("completed"))
                print(f"[todo] {done}/{len(items)} — "
                      + " | ".join(("✓" if i.get("completed") else "○") + " " + i.get("text", "")[:30]
                                   for i in items), flush=True)
        elif it == "patch":
            if t == "item.completed":
                print(f"[patch] applied", flush=True)
        # 其余 item 类型 (output_text/reasoning_summary 等) 静默, 不刷屏
    # 其余顶层事件类型静默


async def run_codex(
    prompt: str,
    *,
    cwd: Path | None = None,
    model: str | None = DEFAULT_MODEL,
    sandbox: str = "workspace-write",
    config_overrides: list[str] | None = None,
    output_schema: Path | None = None,
    add_dirs: list[str] | None = None,
    ephemeral: bool = True,
    extra_args: list[str] | None = None,
    prompt_first: bool = False,
    prompt_via_stdin: bool | None = None,
    timeout_s: float | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run ``codex exec --json`` and stream events; return a summary dict.

    ``sandbox`` controls what Codex may do with shell commands:
    ``read-only`` / ``workspace-write`` / ``danger-full-access``. Default
    ``workspace-write`` lets it edit files in cwd.

    ``prompt_first`` places the PROMPT before ``extra_args`` — use when
    ``extra_args`` holds ``-i <images>`` (variadic, would eat the prompt).

    ``prompt_via_stdin`` routes the prompt through stdin instead of the PROMPT
    positional argv. ``None`` (default) auto-selects stdin when the prompt
    exceeds ~96KB, since a single argv element >128KB (Linux MAX_ARG_STRLEN)
    makes execve fail with E2BIG ("Argument list too long"). codex reads
    instructions from stdin when no positional PROMPT is given; we write the
    prompt then close the pipe (EOF) so codex still exits cleanly.

    Returns ``{"ok": bool, "last_text": str, "all_text": str,
    "agent_texts": [...], "usage": dict, "events": [...]}``.
    """
    cwd = cwd or Path.cwd()
    # 超长 prompt 走 stdin: 作为单个 argv 元素超过 MAX_ARG_STRLEN(128KB) 时 execve
    # 会 E2BIG。codex 不给位置参数即从 stdin 读指令; 写完 close 送达 EOF, 照常退出。
    prompt_bytes = prompt.encode("utf-8", "replace")
    if prompt_via_stdin is None:
        prompt_via_stdin = len(prompt_bytes) > _PROMPT_STDIN_THRESHOLD
    key_overrides, proc_env = _key_injection()
    cmd = _build_cmd(
        prompt=prompt, cwd=cwd, model=model, sandbox=sandbox,
        config_overrides=key_overrides + (config_overrides or []),
        output_schema=output_schema,
        add_dirs=add_dirs or [],
        ephemeral=ephemeral,
        extra_args=extra_args or [],
        prompt_first=prompt_first,
        prompt_via_stdin=prompt_via_stdin,
    )
    if verbose:
        _via = "  [prompt via stdin]" if prompt_via_stdin else ""
        print(f"[demo] cmd: {' '.join(cmd[:6])} …  (cwd={cwd}, sandbox={sandbox}){_via}")
        print(f"[demo] prompt: {prompt[:200]}{'…' if len(prompt) > 200 else ''}"
              f"  ({len(prompt_bytes)} bytes)")
        print("-" * 70)

    events: list[dict[str, Any]] = []
    agent_texts: list[str] = []
    last_text = ""
    usage: dict[str, Any] = {}
    ok = False

    # ── 防 pipe 死锁的三项措施 ──────────────────────────────────────────
    # (1) stderr → 临时文件, 不走 PIPE: codex 在 xhigh reasoning 下会往 stderr
    #     刷大量 trace 日志, 64KB 管道极易写满 → codex pipe_write 阻塞 → 整进程
    #     hang。重定向到文件后这根管子彻底不存在, 末尾再读出来做诊断。
    # (2) stdout 按 *块* 读 (read(chunk)) 而非按行读 (readline): codex --json 每
    #     条事件一行, 但单条 JSON (带大段 command 输出 / reasoning dump) 可能
    #     >64KB。asyncio StreamReader 的 64KB 高水位会在遇到换行前 pause_reading,
    #     剩余行尾卡在 OS 管道 → readline 永远等不到换行 → codex 写满管道 → 互锁。
    #     read(chunk) 不需要换行就返回, 总能抽干缓冲 → 不会卡在单行上。
    # (3) start_new_session + killpg: codex 的 node shim 会 fork 出 rust 二进制
    #     后自己退出, rust 被 init 收养 (PPID=1)。proc.kill() 只杀 python 记录的
    #     已死 shim, 杀不到孤儿 rust → 之前即使 600s 超时也救不回来。放进独立
    #     进程组后用 os.killpg 杀整组, 覆盖被收养的 rust 二进制。
    stderr_tf = tempfile.TemporaryFile()
    event_stream = None
    if job_dir := os.environ.get("PHYSICAL_RSI_JOB_DIR"):
        try:
            event_stream = open(Path(job_dir).parent / "codex.stream.jsonl",
                "a", encoding="utf-8", buffering=1,
                opener=lambda path, flags: os.open(path, flags, 0o600))
        except OSError:
            pass
    stderr_text = ""
    timed_out = False
    try:
        # stdin: 走 stdin 喂 prompt 时用 PIPE (写完即 close 送达 EOF, 等同 DEVNULL
        # 不阻塞); 否则 DEVNULL 让 codex 不卡在 "additional input from stdin"。
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=stderr_tf,
            stdin=(asyncio.subprocess.PIPE if prompt_via_stdin
                   else asyncio.subprocess.DEVNULL),
            start_new_session=True,
            env=proc_env,
        )
        # 趁 shim 还活着尽早抓 pgid (shim 退出后 proc.pid 变成已死 PID,
        # os.getpgid 会失败); 抓到后即使 rust 被收养, pgid 仍有效。
        try:
            _pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            _pgid = None

        async def _feed_stdin() -> None:
            """把 prompt 写进 codex 的 stdin 然后 close(EOF)。codex 不给位置参数时
            从 stdin 读指令直到 EOF; 写完 close 即 '指令完毕', codex 起跑, 之后任何
            stdin 读取也见 EOF → 干净退出 (不阻塞, 等同 stdin=DEVNULL)。drain() 处理
            大 prompt 的反压 (OS 管道 64KB, codex 边读边抽干)。"""
            if proc.stdin is None:
                return
            try:
                proc.stdin.write(prompt_bytes)
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                # codex 提前退出 (参数错/崩) → 写无意义, 直接关。
                pass
            finally:
                try:
                    proc.stdin.close()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        async def _consume_stdout() -> None:
            nonlocal last_text, usage, ok
            assert proc.stdout is not None
            buf = b""
            while True:
                chunk = await proc.stdout.read(65536)
                if not chunk:
                    if buf:           # 收尾: 末尾无换行的残留行也试解析一次
                        _handle_line(buf.decode("utf-8", "replace"))
                    break
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for raw in lines:
                    _handle_line(raw.decode("utf-8", "replace"))

        def _handle_line(line: str) -> None:
            nonlocal last_text, usage, ok
            line = line.strip()
            if not line:
                return
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                if verbose:
                    print(f"[raw] {line[:240]}")
                return
            events.append(evt)
            if event_stream is not None:
                try:
                    event_stream.write(line + "\n")
                except OSError:
                    pass  # Monitoring must not interrupt the agent.
            if verbose:
                _print_event(evt)
            # Preserve every agent message. Some workflows ask Codex to emit
            # structured data before editing files, then finish with a summary.
            if (evt.get("type") == "item.completed"
                    and (evt.get("item") or {}).get("type") == "agent_message"):
                text = (evt.get("item") or {}).get("text", "")
                if text:
                    agent_texts.append(text)
                    last_text = text
            if evt.get("type") == "turn.completed":
                usage = evt.get("usage", {}) or {}
                ok = True

        def _kill_tree() -> None:
            """杀整个进程组 (覆盖孤儿 rust 二进制); pgid 拿不到时退回 proc.kill()。"""
            if _pgid is not None:
                try:
                    os.killpg(_pgid, signal.SIGKILL)
                    return
                except (ProcessLookupError, PermissionError):
                    pass
            try:
                proc.kill()
            except ProcessLookupError:
                pass

        try:
            # stdout 消费 + (若走 stdin) 喂 prompt; 超时由 wait(timeout=) 兜底
            _tasks = {asyncio.ensure_future(_consume_stdout())}
            if prompt_via_stdin:
                _tasks.add(asyncio.ensure_future(_feed_stdin()))
            done, pending = await asyncio.wait(_tasks, timeout=timeout_s)
            # 取消任何还在跑的消费者 (进程可能已结束但管道读取协程未返回)
            for t in pending:
                t.cancel()
            # stdout 还没 EOF → 超时了, 杀整组
            if proc.returncode is None:
                timed_out = True
                _kill_tree()
                await proc.wait()
            else:
                await proc.wait()
        except asyncio.TimeoutError:
            timed_out = True
            _kill_tree()
            await proc.wait()
        finally:
            if proc.returncode is None:
                _kill_tree()
                await proc.wait()

        if timed_out and verbose:
            print(f"[demo] timed out after {timeout_s}s", file=sys.stderr)
    finally:
        # stderr 走的是临时文件, 末尾读出来用于诊断 (gateway/HTTP 错误藏在这里)
        try:
            stderr_tf.seek(0)
            stderr_text = stderr_tf.read().decode("utf-8", "replace").strip()
        except Exception:
            stderr_text = ""
        stderr_tf.close()
        if event_stream is not None:
            event_stream.close()

    # surface stderr when codex failed without a clean turn.completed — this is
    # where gateway/HTTP errors hide; without it the caller only sees the empty stdout.
    if not ok and stderr_text:
        tail = stderr_text[-1200:] if len(stderr_text) > 1200 else stderr_text
        print(f"[codex] stderr (codex failed, ok=False):\n{tail}", file=sys.stderr, flush=True)
    elif stderr_text and verbose:
        print(f"[demo] stderr:\n{stderr_text[-600:]}")

    if verbose:
        print("-" * 70)
        print(f"[result] ok={ok} exit={proc.returncode}")
        if last_text:
            print(f"[result] last_text: {last_text}")
    all_text = "\n\n".join(agent_texts)
    return {"ok": ok, "timed_out": timed_out,
            "last_text": last_text, "all_text": all_text,
            "agent_texts": agent_texts, "usage": usage, "events": events,
            "stderr": stderr_text, "returncode": proc.returncode}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OpenAI Codex CLI (exec --json) demo")
    p.add_argument("prompt", nargs="?", default=SELF_TEST_PROMPT,
                   help="prompt (default: built-in self-test)")
    p.add_argument("--cwd", default=os.getcwd(), help="working dir (-C)")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="model override (default: configs/models.yaml coder.model)")
    p.add_argument("-s", "--sandbox", default="workspace-write",
                   choices=["read-only", "workspace-write", "danger-full-access"])
    p.add_argument("-c", "--config", action="append", default=[],
                   help="config override key=value (repeatable)")
    p.add_argument("--output-schema", help="JSON Schema file for structured final response")
    p.add_argument("--add-dir", action="append", default=[], help="extra writable dir (repeatable)")
    p.add_argument("--no-ephemeral", action="store_true", help="persist session files")
    p.add_argument("--timeout", type=float, default=300.0, help="timeout seconds")
    p.add_argument("--json-out", help="write captured events JSONL to this file")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    result = asyncio.run(run_codex(
        args.prompt,
        cwd=Path(args.cwd),
        model=args.model,
        sandbox=args.sandbox,
        config_overrides=args.config,
        output_schema=Path(args.output_schema) if args.output_schema else None,
        add_dirs=args.add_dir,
        ephemeral=not args.no_ephemeral,
        timeout_s=args.timeout,
        verbose=True,
    ))
    if args.json_out:
        Path(args.json_out).write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in result["events"]) + "\n"
        )
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
