"""Full transcript logger for the evolution loop (Codex writes, Gemini diagnoses).

One round =::

    ①   Codex EDITS the target code     (per the previous ③④ instruction)  [write]
    ②   the evolved code runs on every episode of the evaluation batch      [exec]
    ②.5 Gemini diagnoses the rollout video against the task graph            [read]
    ③④  Codex SELF-REVIEWS + SYNTHESIZES → the instruction that drives ①    [read]

This logger records everything so a reader can reconstruct exactly what each
agent saw, said, and changed at every step::

    run_dir/
      run_meta.json
      transcript.md                       # human-readable story line
      success_contract.md
      expert_description/<suite>.md       # ②.5 G1 (cached, once per suite)
      runs/round_NNN/
        codex_edit.md                     # ① prompt + event stream + final note
        probe_edit_attemptN.md            # ①.6 probe fixes
        codex_analysis.md                 # ③④ self-review + next instruction
        video_diagnosis.md                # ②.5 G2, base suite
        video_diagnosis/<suite>.md        # ②.5 G2, every eval suite
        trace.md  stderr.log              # ② rollout diagnosis
        diff.md                           # this round's before→after diff
        round_report.md
        code/before/  code/after/         # target-file snapshots
      final/diff.md

Codex events come from :func:`harnesspai.agents.codex.run_codex` (JSONL dicts).
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from harnesspai.evolution.contract import format_success_contract
from harnesspai.evolution.diagnose.target_state import (
    diff_snapshot_to_targets,
    snapshot_diff,
    snapshot_targets,
    target_state_hash,
)


# --------------------------------------------------------------------------- #
# target snapshot helpers
# --------------------------------------------------------------------------- #
def _dir_diff(before_dir: Path, after_dir: Path) -> str:
    """Diff two code snapshot dirs (this round's before→after edit)."""
    return snapshot_diff(before_dir, after_dir)


def _snapshot_code(targets: list[str], dest_dir: Path) -> None:
    snapshot_targets(targets, dest_dir)


# --------------------------------------------------------------------------- #
# Codex event rendering
# --------------------------------------------------------------------------- #
def _render_codex(events: list[dict]) -> tuple[str, dict[str, Any]]:
    lines: list[str] = []
    usage: dict[str, Any] = {}
    final_text = ""
    for evt in events:
        t = evt.get("type")
        if t == "item.completed":
            item = evt.get("item") or {}
            it = item.get("type")
            if it == "agent_message":
                final_text = item.get("text", "") or final_text
                lines.append(f"- 💬 {item.get('text','')}")
            elif it == "reasoning":
                lines.append(f"- _<reasoning> {(item.get('text','') or '')[:200]}_")
            elif it in ("command_execution", "command_executed"):
                lines.append(f"- 🔧 **bash** `{(item.get('command','') or '')[:200]}`"
                             + (f" (exit {item.get('exit_code')})" if item.get("exit_code") is not None else ""))
            elif it == "error":
                lines.append(f"- ⚠️ error: {item.get('message','')}")
            elif it:
                lines.append(f"- _[{it}]_")
        elif t == "turn.completed":
            usage = evt.get("usage", {}) or {}
    body = "\n".join(lines).strip()
    return body, {"usage": usage, "cost": None, "final_text": final_text}


# --------------------------------------------------------------------------- #
# round-report helpers (slice Codex ③④ sectioned output + summarize diff)
# --------------------------------------------------------------------------- #
_SECTION_RE = re.compile(r'^##\s*(Root cause|Evidence|Next change)\s*$',
                         re.MULTILINE | re.IGNORECASE)
_SECTION_KEY = {"root cause": "root_cause", "evidence": "evidence", "next change": "next_change"}
# variant headings codex emits when it ignores the mandated 3-section format or
# gets truncated by the ③④ timeout (e.g. "## Diagnosis + next instruction"). Routed
# into root_cause so the analysis is not lost.
_VARIANT_RE = re.compile(
    r'^##\s*(Diagnosis(?:\s*[+&·/]\s*[^#\n]*)?|Root[- ]cause analysis|Analysis|'
    r'Next steps?|Changes?|Fix|Plan|Instruction|Conclusion|Summary)\s*$',
    re.MULTILINE | re.IGNORECASE)


def _slice_sections(text: str) -> dict[str, str]:
    """Slice Codex ③④ final_text by the fixed markdown headings
    (## Root cause / ## Evidence / ## Next change). Returns
    ``{"root_cause", "evidence", "next_change"}``; missing sections → "".

    Primary: the three mandated headings. Fallback: when codex times out or
    ignores the format and emits a variant heading (e.g. ``## Diagnosis + fix``),
    route that block into ``root_cause`` so the report still carries the analysis
    instead of dropping it (cut at the next ``##`` heading, e.g. ``## Usage``).
    If no headings at all, ``root_cause`` = whole text."""
    out = {"root_cause": "", "evidence": "", "next_change": ""}
    if not text or not text.strip():
        return out
    matches = list(_SECTION_RE.finditer(text))
    if matches:
        for i, m in enumerate(matches):
            key = _SECTION_KEY[m.group(1).lower()]
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            out[key] = text[start:end].strip()
        return out
    vmatches = list(_VARIANT_RE.finditer(text))
    if vmatches:
        tail = text[vmatches[0].end():]
        nxt = re.search(r'^##\s', tail, re.MULTILINE)
        out["root_cause"] = (tail[:nxt.start()] if nxt else tail).strip()
        return out
    out["root_cause"] = text.strip()
    return out


def _diff_file_summary(diff_text: str) -> str:
    """One-line summary of which files a round's diff touched (+adds -dels)."""
    if not diff_text or not diff_text.strip():
        return "(no changes)"
    files: list[str] = []
    seen: set[str] = set()
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            # diff --git a/foo.py b/foo.py  → take the b/ path
            for p in reversed(parts):
                if p.startswith("b/") and p[2:] not in seen:
                    files.append(p[2:])
                    seen.add(p[2:])
                    break
    if not files:
        for line in diff_text.splitlines():
            if line.startswith("+++ b/") and line[6:] not in seen:
                files.append(line[6:])
                seen.add(line[6:])
    adds = sum(1 for l in diff_text.splitlines()
               if l.startswith("+") and not l.startswith("+++"))
    dels = sum(1 for l in diff_text.splitlines()
               if l.startswith("-") and not l.startswith("---"))
    return f"{', '.join(files) or '(?)'}  (+{adds} -{dels} lines)"


# --------------------------------------------------------------------------- #
# Logger
# --------------------------------------------------------------------------- #
class TranscriptLogger:
    """Writes the evolution run directory and transcript."""

    def __init__(self, run_dir: str | Path, *, coder_name: str = "Codex"):
        self.run_dir = Path(run_dir)
        self._coder_name = coder_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "runs").mkdir(exist_ok=True)
        (self.run_dir / "final").mkdir(exist_ok=True)
        self._meta: dict[str, Any] = {"started": _now(), "rounds": [], "coder": coder_name}
        self._transcript_lines: list[str] = []
        self._round_vdiag: dict[int, tuple[str, str | None]] = {}  # round → (status, error)
        self._round_edit_note: dict[int, str] = {}  # round → last writer final note (① / ①.6)
        self._baseline_dir = self.run_dir / "target_baseline"
        self._working_targets: list[str] = []

    # -- run level --
    def start_run(self, *, task: str, targets: list[str], task_module: str,
                  graph: str, codex_model: str, rounds: int,
                  episode_start: int | None = None,
                  episode_end: int | None = None,
                  eval_gpus: list[int] | None = None,
                  eval_parallel: int = 1,
                  probe_max_attempts: int | None = None,
                  working_targets: list[str] | None = None,
                  candidate_root: str | Path | None = None,
                  resume_from: str | Path | None = None,
                  success_contract: dict[str, Any] | None = None) -> None:
        self._working_targets = list(working_targets or targets)
        self._meta.update({
            "task": task, "targets": targets, "task_module": task_module,
            "graph": graph, "codex_model": codex_model, "max_rounds": rounds,
        })
        if episode_start is not None and episode_end is not None:
            self._meta["episode_range"] = [episode_start, episode_end]
        self._meta["eval_gpus"] = eval_gpus or []
        self._meta["eval_parallel"] = eval_parallel
        if probe_max_attempts is not None:
            self._meta["probe_max_attempts"] = probe_max_attempts
        if working_targets is not None:
            self._meta["candidate_targets"] = self._working_targets
        if candidate_root is not None:
            self._meta["candidate_root"] = str(candidate_root)
        if resume_from is not None:
            self._meta["resume_from"] = str(resume_from)
        if success_contract is not None:
            contract_text = format_success_contract(success_contract)
            self._meta["success_contract"] = success_contract
            (self.run_dir / "success_contract.md").write_text(
                contract_text + "\n", encoding="utf-8"
            )
        snapshot_targets(self._working_targets, self._baseline_dir)
        self._meta["target_baseline_hash"] = target_state_hash(self._working_targets)
        coder = self._coder_name.lower().replace(" ", "-")
        self._meta["loop"] = (f"{coder}-edit(workspace-write) → preflight/probe → rollout "
                              f"→ gemini-diagnose → gate → {coder}-self-review-synth")
        loop_line = (f"Loop per round: ① {self._coder_name} edits (workspace-write) → ② run evolved "
                     f"code → ②.5 Gemini diagnoses vs. graph → ③④ {self._coder_name} self-reviews + "
                     "synthesizes → instruction for ①.")
        writer_line = (f"started {self._meta['started']} | writer={self._coder_name}({codex_model}) "
                       f"| diagnoser=Gemini")
        self._transcript_lines += [
            f"# Evolution: {task[:120]}",
            writer_line,
            f"target={targets} | graph={graph} | task_module={task_module}",
            "",
            loop_line,
            "",
            "## Task",
            task,
            "",
        ]
        if resume_from is not None:
            self._transcript_lines += [
                "## Resume",
                f"Continued from candidate state: {resume_from}",
                "",
            ]
        if success_contract is not None:
            self._transcript_lines += [
                "## Success Contract",
                format_success_contract(success_contract),
                "",
            ]
        print(f"[logger] run dir: {self.run_dir}")

    def end_run(self, *, converged: bool, final_hash: str, total_cost: float | None) -> None:
        self._meta["ended"] = _now()
        self._meta["converged"] = converged
        self._meta["final_hash"] = final_hash
        self._meta["total_cost"] = total_cost
        self._meta["rounds"] = self._meta.get("rounds", [])
        (self.run_dir / "run_meta.json").write_text(
            json.dumps(self._meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self._flush_transcript()
        # final diff from the exact target state at run start
        (self.run_dir / "final" / "diff.md").write_text(
            self.target_diff(), encoding="utf-8")

    def target_diff(self) -> str:
        """Return the current target changes relative to this run's baseline."""
        return diff_snapshot_to_targets(self._baseline_dir, self._working_targets)

    def target_hash(self) -> str:
        """Return a content hash that includes untracked target files."""
        return target_state_hash(self._working_targets)

    # -- round level --
    def _round_dir(self, r: int) -> Path:
        d = self.run_dir / "runs" / f"round_{r:03d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def start_round(self, r: int) -> Path:
        rd = self._round_dir(r)
        # snapshot the code entering this round (before the edit)
        _snapshot_code(self._working_targets, rd / "code" / "before")
        self._transcript_lines += [f"──────── Round {r} ────────", ""]
        return rd

    # -- ① Codex EDIT (writer, workspace-write) --
    def log_codex_edit(self, r: int, *, events: list, prompt: str,
                       duration: float | None = None) -> dict:
        """① write step: codex_edit.md + code/after snapshot + diff.md. Returns info."""
        rd = self._round_dir(r)
        body, info = _render_codex(events)
        (rd / "codex_edit.md").write_text(
            f"# Round {r} — ① {self._coder_name} EDIT (writer, workspace-write)\n"
            f"model: {self._meta.get('codex_model','?')} | duration: {duration or '?'}s\n\n"
            f"## Prompt\n{prompt}\n\n"
            f"## Event stream\n{body}\n\n"
            f"## Final note\n{info['final_text']}\n\n"
            f"## Usage\n{json.dumps(info['usage'], ensure_ascii=False, indent=2)}\n",
            encoding="utf-8")
        # snapshot the evolved code + this-round before→after diff
        _snapshot_code(self._working_targets, rd / "code" / "after")
        round_diff = _dir_diff(rd / "code" / "before", rd / "code" / "after")
        (rd / "diff.md").write_text(round_diff, encoding="utf-8")
        self._round_edit_note[r] = info["final_text"]
        self._transcript_lines += [
            f"### ① [{self._coder_name} edit] round {r}",
            (info["final_text"] or body)[:600],
            "",
        ]
        return info

    # -- ①.6 PROBE-fix (in-round probe repair write step) --
    def log_probe_edit(self, r: int, *, attempt: int, prompt: str,
                       events: list | None = None,
                       duration: float | None = None) -> dict:
        """①.6 probe repair: after a failed probe the writer fixes last round's failed
        episodes. Writes probe_edit_attemptN.md (codex_edit.md is kept), re-snapshots
        code/after and rewrites diff.md so ③④ sees the code after the probe fix."""
        rd = self._round_dir(r)
        body, info = _render_codex(events or [])
        (rd / f"probe_edit_attempt{attempt}.md").write_text(
            f"# Round {r} — ①.6 PROBE-fix ({self._coder_name} EDIT, workspace-write)\n"
            f"attempt: {attempt}/{2} | duration: {duration or '?'}s\n\n"
            f"## Prompt\n{prompt}\n\n"
            f"## Event stream\n{body}\n\n"
            f"## Final note\n{info['final_text']}\n\n"
            f"## Usage\n{json.dumps(info['usage'], ensure_ascii=False, indent=2)}\n",
            encoding="utf-8")
        # re-snapshot after + rewrite diff.md (includes the probe fix, like log_codex_edit)
        _snapshot_code(self._working_targets, rd / "code" / "after")
        round_diff = _dir_diff(rd / "code" / "before", rd / "code" / "after")
        (rd / "diff.md").write_text(round_diff, encoding="utf-8")
        self._round_edit_note[r] = info["final_text"]
        self._transcript_lines += [
            f"### ①.6 [Probe-fix] round {r} attempt {attempt} ({self._coder_name})",
            (info["final_text"] or body)[:400],
            "",
        ]
        return info

    # -- ③④ Codex ANALYZE + SYNTHESIZE (read-only; produces instruction for ①) --
    # memory/skill/writeback.py reads codex_analysis.md by name — do not rename it.
    def log_codex_analysis(self, r: int, *, events: list, prompt: str,
                           duration: float | None = None) -> dict:
        rd = self._round_dir(r)
        body, info = _render_codex(events)
        header = f"③④ {self._coder_name} self-review + synthesis (read-only)"
        (rd / "codex_analysis.md").write_text(
            f"# Round {r} — {header}\n"
            f"model: {self._meta.get('codex_model','?')} | duration: {duration or '?'}s\n\n"
            f"## Prompt\n{prompt}\n\n"
            f"## Event stream\n{body}\n\n"
            f"## Diagnosis + next-round instruction\n{info['final_text']}\n\n"
            f"## Usage\n{json.dumps(info['usage'], ensure_ascii=False, indent=2)}\n",
            encoding="utf-8")
        self._transcript_lines += [
            f"### ③④ [{self._coder_name} self-review → next instruction] round {r}",
            info["final_text"][:800],
            f"📊 {json.dumps(info['usage'])}",
            "",
        ]
        return info

    # -- ② batch rollout eval --
    def log_eval(self, r: int, *, rollout_result: dict) -> None:
        rd = self._round_dir(r)
        diag = rollout_result.get("diagnostics") or {}
        pf = rollout_result.get("phase_frames") or []
        trace_lines = [
            f"# Round {r} — ② Eval trace (evolved code rollout)",
            f"process_ok={rollout_result.get('process_ok', rollout_result.get('ok'))} "
            f"task_success={rollout_result.get('task_success')} "
            f"exit={rollout_result['exit_code']} success={rollout_result['success']}",
        ]
        if rollout_result.get("target_mismatch"):
            trace_lines.append("target_mismatch: true (hard convergence gate)")
        if rollout_result.get("task_identity_mismatch"):
            trace_lines.append("task_identity_mismatch: true (hard convergence gate)")
        identity = rollout_result.get("task_identity")
        if isinstance(identity, dict):
            trace_lines.append(
                f"task_identity expected={identity.get('expected_task_id')} "
                f"graph={identity.get('graph_task_id')} "
                f"runtime={identity.get('module_task_id')}"
            )
            for error in identity.get("errors", [])[:4]:
                trace_lines.append(f"task_identity_error: {error}")
        if rollout_result.get("episode_results"):
            trace_lines.append(
                f"episode_range=[{rollout_result.get('episode_start')},"
                f"{rollout_result.get('episode_end')}) "
                f"success={rollout_result.get('success_count')}/"
                f"{rollout_result.get('episode_count')} "
                f"rate={rollout_result.get('success_rate', 0.0):.3f} "
                f"failed={rollout_result.get('failed_episodes', [])} "
                f"index_mismatch={rollout_result.get('episode_index_mismatches', [])}"
            )
        for item in rollout_result.get("per_suite", []) or []:
            trace_lines.append(
                f"suite={item.get('suite')} process_ok={item.get('process_ok')} "
                f"task_success={item.get('task_success')} success={item.get('success')} "
                f"gpus={item.get('eval_gpus', [])} parallel={item.get('eval_parallel', 1)} "
                f"termination={item.get('termination') or ''}"
            )
        if diag:
            trace_lines += [
                f"termination: {diag.get('termination','')}",
                f"error: {diag.get('error','')}",
            ]
        if pf:
            trace_lines.append("## Primitive sequence (by phase)")
            for p in pf:
                trace_lines.append(f"- {p['label']} frames[{p.get('start')}:{p.get('end')}]")
        (rd / "trace.md").write_text("\n".join(trace_lines), encoding="utf-8")
        (rd / "stderr.log").write_text(rollout_result.get("stderr", "") or "(none)", encoding="utf-8")
        phase_summary = ", ".join(
            "{}[{}:{}]".format(p["label"], p.get("start"), p.get("end")) for p in pf
        )
        self._transcript_lines += [
            f"### ② [Eval] round {r}",
            f"success={rollout_result['success']} | {phase_summary}",
            "",
        ]

    def mark_skills_written(self, *, written: list[str], ok: bool,
                            error: str | None) -> None:
        """Record the post-convergence skill writeback outcome as THREE distinguishable
        fields so run_meta can tell the three states apart:

        * ``skills_written`` ABSENT  → never tried (run did not converge / writeback
          disabled). Set by NOT calling this method at all.
        * ``skills_written=[]`` + ``skills_writeback_ok=False`` + ``error`` → writeback
          was attempted (the run converged) but crashed / shrank. Previously this was
          indistinguishable from "no skills" because only the (empty) list landed on
          disk and the error was merely print()ed to stdout.
        * ``skills_written=[...]`` + ``ok=True`` → success.
        """
        self._meta["skills_written"] = written
        self._meta["skills_writeback_ok"] = ok
        self._meta["skills_writeback_error"] = error
        if ok and written:
            self._transcript_lines += [
                "### 📚 [Skill writeback] converged → skill_library",
                *[f"- {p}" for p in written],
                "",
            ]
        elif error:
            self._transcript_lines += [
                "### ⚠️ [Skill writeback] FAILED — see run_meta.skills_writeback_error",
                f"- {error}",
                "",
            ]

    def log_expert_description(self, suite: str, text: str) -> None:
        """②.5 G1: Gemini's graph-grounded reading of the baseline video. Same for
        every round (cached), so it is written once per suite at the run level."""
        p = self.run_dir / "expert_description" / f"{suite}.md"
        if p.is_file():
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        self._transcript_lines += [
            f"### ②.5 [Expert description] {suite} — see expert_description/{suite}.md",
            "",
        ]

    def log_suite_video_diagnosis(self, r: int, suite: str, report: str) -> None:
        """②.5 G2 for one eval suite: ``round_NNN/video_diagnosis/<suite>.md``."""
        p = self._round_dir(r) / "video_diagnosis" / f"{suite}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(report, encoding="utf-8")

    def log_video_diagnosis(self, r: int, report: str) -> None:
        """②.5: write the gemini expert-vs-rollout video diagnosis to its own md
        and add a one-line pointer to the transcript."""
        rd = self._round_dir(r)
        (rd / "video_diagnosis.md").write_text(report, encoding="utf-8")
        self._transcript_lines += [
            f"### ②.5 [Video diagnosis] round {r} — see video_diagnosis.md",
            "",
        ]

    def mark_promoted(self, promoted: list[str]) -> None:
        """Record which candidate files were promoted into code_library on success."""
        self._meta["promoted_to_code_library"] = promoted
        if promoted:
            self._transcript_lines += [
                "### ✅ [Promote] validated candidate → code_library",
                *[f"- {p}" for p in promoted],
                "",
            ]

    def log_video_diag_outcome(self, r: int, *, status: str,
                               error: str | None = None) -> None:
        """Record the ②.5 video-diagnosis outcome for round r — THREE-state, mirroring
        ``mark_skills_written``. Previously a gemini 401 (empty API_KEY) raised inside
        the ②.5 try/except, was merely print()ed to stdout (never landed on disk),
        and left ``video_diag=""`` — indistinguishable from "disabled" in run_meta.

        status: ``"ok"`` | ``"failed"`` | ``"skipped"`` | ``"disabled"``. Cached so
        ``end_round`` can land ``video_diag_status``/``video_diag_error`` on the
        per-round run_meta entry; also writes a transcript line so the failure is
        visible in transcript.md.
        """
        self._round_vdiag[r] = (status, error)
        if status == "failed" and error:
            self._transcript_lines += [
                f"### ⚠️ [Video diagnosis] round {r} FAILED — {error}",
                "",
            ]
        elif status == "skipped":
            self._transcript_lines += [
                f"### ②.5 [Video diagnosis] round {r} skipped "
                "(base suite has no rollout video / no expert baseline video)",
                "",
            ]

    def write_round_report(self, r: int, *, rollout_result: dict,
                           codex_final_text: str, video_diag: str = "",
                           codex_duration: float | None = None,
                           video_diag_enabled: bool = True,
                           video_diag_error: str | None = None) -> None:
        """Write a human-readable per-round report (``round_NNN/round_report.md``).

        Seven sections: Overview / Root cause / Codex inputs / Evidence / Next change /
        Code changes this round / Files. Gathers the info scattered across trace.md /
        codex_analysis.md / diff.md / video_diagnosis.md into one scannable doc, and
        links every per-round file plus the run-level G1 expert descriptions.
        Pure output — gates nothing."""
        rd = self._round_dir(r)
        sec = _slice_sections(codex_final_text)

        sc = rollout_result.get("success_count", 0)
        ec = rollout_result.get("episode_count", 0)
        rate = rollout_result.get("success_rate", 0.0)
        diag = rollout_result.get("diagnostics") or {}

        # ── 1. overview ──
        overview = [f"- success: {sc}/{ec} (rate={rate:.3f})"]
        per_suite = rollout_result.get("per_suite") or []
        if per_suite:
            overview.append("- per suite: " + " / ".join(
                f"{it.get('suite')} {'✓' if it.get('success') else '✗'}"
                for it in per_suite))
        if diag.get("termination") or diag.get("error"):
            overview.append(
                f"- termination: {diag.get('termination') or '(none)'} | "
                f"error: {diag.get('error') or '(none)'}")

        # ── 2. root cause ──
        root_cause = sec["root_cause"] or "(③④ gave no root cause; see codex_analysis.md)"

        # ── 3. what ③④ was given ──
        rollout_line = f"  - rollout result (success={sc}/{ec}"
        if diag.get("termination"):
            rollout_line += f", termination={diag.get('termination')}"
        rollout_line += ")"
        inputs = [
            f"- model: {self._meta.get('codex_model', '?')} | duration: "
            f"{codex_duration if codex_duration is not None else '?'}s | "
            "permissions: read-only sandbox (can Read the evolved code on disk)",
            "- inputs:",
            "  - this round's before→after diff (see [diff.md](diff.md))",
            rollout_line,
            (   # three-state: disabled / failed(+error) / ok / skipped-no-video
                "  - video diagnosis: disabled (--no-video-diagnosis)"
                if not video_diag_enabled else
                f"  - video diagnosis: ❌ failed — {video_diag_error} (see [transcript.md](../../transcript.md))"
                if video_diag_error else
                "  - video diagnosis: Gemini judged each graph node against the expert "
                "description (see [video_diagnosis.md](video_diagnosis.md) and section 7)"
                if video_diag else
                "  - video diagnosis: skipped (base suite has no rollout video / no expert baseline video)"
            ),
        ]

        # ── 4. evidence ──
        evidence = sec["evidence"] or (
            "(③④ did not use the sections; its text is under Root cause above — see codex_analysis.md)"
            if sec["root_cause"] else
            "(③④ gave no evidence; see codex_analysis.md)")

        # ── 5. next change ──
        next_change = sec["next_change"] or (
            "(③④ did not use the sections; see the end of Root cause above or codex_analysis.md)"
            if sec["root_cause"] else
            "(③④ gave no next-round instruction; see codex_analysis.md)")

        # ── 6. code changes this round ──
        diff_path = rd / "diff.md"
        diff_text = diff_path.read_text(encoding="utf-8") if diff_path.is_file() else ""
        change_summary = _diff_file_summary(diff_text)
        edit_note = (self._round_edit_note.get(r) or "").strip()
        edit_note_lines = edit_note.splitlines()
        note_excerpt = [f"  > {ln}" if ln else "  >" for ln in edit_note_lines[:12]]
        if len(edit_note_lines) > 12:
            note_excerpt.append("  > … (see the writer files in section 7)")

        # ── 7. files ──
        def _link(path: Path, label: str | None = None) -> str:
            rel = path.relative_to(rd) if path.is_relative_to(rd) else Path("../..") / path.relative_to(self.run_dir)
            return f"[{label or rel.as_posix()}]({rel.as_posix()})"

        files: list[str] = []
        writer = [rd / "codex_edit.md", *sorted(rd.glob("probe_edit_attempt*.md"))]
        writer = [p for p in writer if p.is_file()]
        if writer:
            files.append("- ① writer (C1) prompt + events + note: "
                         + ", ".join(_link(p) for p in writer))
        if (rd / "codex_analysis.md").is_file():
            files.append("- ③④ self-review (C3) prompt + output: "
                         + _link(rd / "codex_analysis.md"))
        g1 = sorted((self.run_dir / "expert_description").glob("*.md"))
        if g1:
            files.append("- ②.5 expert description (G1, reference for G2): "
                         + ", ".join(_link(p, p.stem) for p in g1))
        g2 = [rd / "video_diagnosis.md"] if (rd / "video_diagnosis.md").is_file() else []
        g2 += sorted((rd / "video_diagnosis").glob("*.md"))
        if g2:
            files.append("- ②.5 video diagnosis (G2): "
                         + ", ".join(_link(p, "base" if p.name == "video_diagnosis.md" else p.stem)
                                     for p in g2))
        rollout_files = [p for p in (rd / "trace.md", rd / "stderr.log") if p.is_file()]
        if rollout_files:
            files.append("- ② rollout: " + ", ".join(_link(p) for p in rollout_files))
        if diff_path.is_file():
            files.append("- code diff: " + _link(diff_path))

        report = "\n".join([
            f"# Round {r} — report",
            "",
            "## 1. Overview",
            *overview,
            "",
            "## 2. Root cause",
            root_cause,
            "",
            f"## 3. {self._coder_name} inputs",
            *inputs,
            "",
            "## 4. Evidence",
            evidence,
            "",
            "## 5. Next change",
            next_change,
            "",
            "## 6. Code changes this round",
            f"- {change_summary}",
            *(["- writer's note:", *note_excerpt] if note_excerpt else []),
            "- see [diff.md](diff.md)",
            "",
            "## 7. Files",
            *(files or ["- (none)"]),
            "",
        ])
        (rd / "round_report.md").write_text(report, encoding="utf-8")
        self._transcript_lines += [
            f"### 📄 [Report] round {r} — see round_report.md",
            "",
        ]

    def end_round(self, r: int, *, converged: bool, hash_after: str) -> None:
        entry = {
            "round": r, "converged": converged, "hash_after": hash_after,
        }
        vdiag = self._round_vdiag.get(r)
        if vdiag:
            entry["video_diag_status"], entry["video_diag_error"] = vdiag
        self._meta.setdefault("rounds", []).append(entry)

    def _flush_transcript(self) -> None:
        (self.run_dir / "transcript.md").write_text(
            "\n".join(self._transcript_lines), encoding="utf-8")


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
