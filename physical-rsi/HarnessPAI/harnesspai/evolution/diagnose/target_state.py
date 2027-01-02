"""Target-file snapshots and runtime task contracts for evolution.

The evolution targets are often generated files and may be untracked. Git's
working-tree diff therefore cannot be the source of truth for round diffs or
convergence hashes. This module keeps a content-based view of target files and
reads the authoritative ``(:language ...)`` form from the selected LIBERO BDDL.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from harnesspai import config
from harnesspai.envs.libero import bddl as libero_bddl
from typing import Any, Iterable


_LANGUAGE_RE = re.compile(r"\(:language\s+(.*?)\s*\)", re.IGNORECASE | re.DOTALL)
_ARTICLE_RE = re.compile(r"\b(?:a|an|the|both)\b", re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^a-z0-9]+", re.IGNORECASE)


def _repo_root() -> Path:
    return config.ROOT


def _bddl_root() -> Path:
    configured = os.environ.get("LIBERO_BDDL_ROOT")
    if configured:
        return Path(configured).expanduser()
    return config.LIBERO_DATA_DIR / "bddl_files"


def _target_key(path: str | Path) -> str:
    value = Path(path)
    try:
        return value.resolve().relative_to(_repo_root()).as_posix()
    except ValueError:
        return value.resolve().as_posix().lstrip("/")


def _snapshot_path(snapshot_dir: Path, target: str | Path) -> Path:
    key = _target_key(target)
    return snapshot_dir / "files" / key


def snapshot_targets(targets: Iterable[str | Path], snapshot_dir: str | Path) -> dict[str, Any]:
    """Copy target contents into a deterministic snapshot directory."""
    root = Path(snapshot_dir)
    root.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    for target in targets:
        source = Path(target)
        key = _target_key(target)
        destination = _snapshot_path(root, target)
        exists = source.is_file()
        record: dict[str, Any] = {"path": key, "exists": exists}
        if exists:
            destination.parent.mkdir(parents=True, exist_ok=True)
            data = source.read_bytes()
            destination.write_bytes(data)
            record["sha256"] = hashlib.sha256(data).hexdigest()
        files.append(record)
    manifest = {"files": sorted(files, key=lambda item: item["path"])}
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def _load_manifest(snapshot_dir: Path) -> dict[str, dict[str, Any]]:
    path = snapshot_dir / "manifest.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {item["path"]: item for item in data.get("files", []) if item.get("path")}


def _read_snapshot_bytes(snapshot_dir: Path, key: str) -> bytes:
    return (snapshot_dir / "files" / key).read_bytes()


def snapshot_diff(before_dir: str | Path, after_dir: str | Path) -> str:
    """Return a unified diff for two target snapshots, including new files."""
    before = Path(before_dir)
    after = Path(after_dir)
    before_manifest = _load_manifest(before)
    after_manifest = _load_manifest(after)
    keys = sorted(set(before_manifest) | set(after_manifest))
    chunks: list[str] = []
    for key in keys:
        before_item = before_manifest.get(key, {"exists": False})
        after_item = after_manifest.get(key, {"exists": False})
        before_exists = bool(before_item.get("exists"))
        after_exists = bool(after_item.get("exists"))
        if before_exists and after_exists and before_item.get("sha256") == after_item.get("sha256"):
            continue
        before_text = ""
        after_text = ""
        if before_exists:
            before_text = _read_snapshot_bytes(before, key).decode("utf-8", errors="replace")
        if after_exists:
            after_text = _read_snapshot_bytes(after, key).decode("utf-8", errors="replace")
        if "\x00" in before_text or "\x00" in after_text:
            chunks.append(
                f"diff --target a/{key} b/{key}\n"
                f"- binary: {before_item.get('sha256', '(missing)')}\n"
                f"+ binary: {after_item.get('sha256', '(missing)')}\n"
            )
            continue
        diff = difflib.unified_diff(
            before_text.splitlines(keepends=True),
            after_text.splitlines(keepends=True),
            fromfile=f"a/{key}",
            tofile=f"b/{key}",
        )
        chunks.append("".join(diff))
    return "\n".join(chunk.rstrip("\n") for chunk in chunks if chunk).strip()


def target_state_hash(targets: Iterable[str | Path]) -> str:
    """Hash target paths and bytes, independent of Git tracking state."""
    digest = hashlib.sha256()
    for target in sorted((str(item) for item in targets), key=_target_key):
        path = Path(target)
        key = _target_key(target)
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        if path.is_file():
            digest.update(path.read_bytes())
        else:
            digest.update(b"<missing>")
        digest.update(b"\0")
    return digest.hexdigest()[:12]


def diff_snapshot_to_targets(snapshot_dir: str | Path, targets: Iterable[str | Path]) -> str:
    """Compare a saved snapshot with the current target contents."""
    with tempfile.TemporaryDirectory(prefix="evolution-targets-") as temp_dir:
        current = Path(temp_dir) / "current"
        snapshot_targets(targets, current)
        return snapshot_diff(snapshot_dir, current)


def _load_task_map() -> dict[str, list[str]]:
    candidates = [
        _bddl_root().parent / "benchmark" / "libero_suite_task_map.py",
        _bddl_root().parent / "libero_suite_task_map.py",
    ]
    map_path = next((path for path in candidates if path.is_file()), None)
    if map_path is None:
        return {}
    try:
        tree = ast.parse(map_path.read_text(encoding="utf-8"), filename=str(map_path))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "libero_task_map"
                for target in node.targets
            ):
                value = ast.literal_eval(node.value)
                return value if isinstance(value, dict) else {}
    except (OSError, SyntaxError, ValueError):
        return {}
    return {}


def _find_bddl_file(suite: str, task_id: int) -> Path | None:
    """Resolve the suite's BDDL via the shared LIBERO task map (also covers the
    LIBERO-PRO ``*_swap`` / ``*_task`` suites, which share the base order)."""
    names = (_load_task_map().get(suite) or [])
    if isinstance(names, list) and 0 <= task_id < len(names):
        candidate = _bddl_root() / suite / f"{names[task_id]}.bddl"
        if candidate.is_file():
            return candidate
    try:
        candidate = libero_bddl.bddl_path(suite, task_id)
    except (KeyError, IndexError):
        return None
    return candidate if candidate.is_file() else None


def _extract_bddl_form(content: str, keyword: str) -> str:
    """Extract one balanced ``(:keyword ...)`` form as normalized text."""
    match = re.search(rf"\(\s*:{re.escape(keyword)}\b", content, re.IGNORECASE)
    if match is None:
        return ""
    depth = 0
    for index in range(match.start(), len(content)):
        char = content[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return " ".join(content[match.start():index + 1].split())
    return ""


def normalize_noun(value: str) -> str:
    value = _ARTICLE_RE.sub(" ", value.lower())
    return " ".join(_PUNCT_RE.sub(" ", value).split())


def _split_nouns(value: str) -> list[str]:
    value = re.sub(r"\b(?:pick\s+up|pick|grab|take|put|place|move)\b", " ", value, flags=re.I)
    value = re.split(
        r"\b(?:between|next\s+to|from|under|on\s+top\s+of|on|in|into|onto|at|near|behind|left\s+of|right\s+of)\b",
        value,
        maxsplit=1,
        flags=re.I,
    )[0]
    value = re.sub(r"\band\s+(?=the\b)", "|", value, flags=re.I)
    nouns: list[str] = []
    for part in value.split("|"):
        noun = normalize_noun(part)
        if noun and noun not in nouns:
            nouns.append(noun)
    return nouns


def extract_target_nouns(language: str) -> list[str]:
    """Extract object noun phrases from a LIBERO language instruction."""
    text = re.sub(r"\s+", " ", language or "").strip().lower()
    if not text:
        return []
    match = re.search(
        r"(?:pick\s+up|pick|grab|take)\s+(?:both\s+)?(.+?)\s+(?:and\s+place|and\s+put|in(?:to)?|on(?:to)?|to)\b",
        text,
    )
    if not match:
        match = re.search(r"put\s+(?:both\s+)?(.+?)\s+(?:in(?:to)?|on(?:to)?|to)\b", text)
    if not match:
        return []
    return _split_nouns(match.group(1))


def extract_observed_nouns(diagnostics: dict[str, Any]) -> list[str]:
    observed: list[str] = []
    for candidate in diagnostics.get("candidates", []) or []:
        noun = normalize_noun(str(candidate.get("noun", "")))
        if noun and noun not in observed:
            observed.append(noun)
    for relation in diagnostics.get("relations", []) or []:
        noun = normalize_noun(str(relation.get("obj", "")))
        if noun and noun not in observed:
            observed.append(noun)
    return observed


def load_task_contract(suite: str, task_id: int) -> dict[str, Any] | None:
    """Load the task's authoritative BDDL language, goal, and target nouns."""
    bddl = _find_bddl_file(suite, task_id)
    if bddl is None:
        return None
    try:
        content = bddl.read_text(encoding="utf-8")
    except OSError:
        return None
    match = _LANGUAGE_RE.search(content)
    goal = _extract_bddl_form(content, "goal")
    if not match and not goal:
        return None
    language = " ".join(match.group(1).split()) if match else ""
    return {
        "suite": suite,
        "task_id": task_id,
        "bddl_path": str(bddl),
        "language": language,
        "goal": goal,
        "target_nouns": extract_target_nouns(language),
    }


def variant_suites(suite: str) -> list[str]:
    """Return the base suite plus available ``_swap``/``_task`` variants."""
    candidates = [suite]
    if not (suite.endswith("_swap") or suite.endswith("_task")):
        candidates.extend([f"{suite}_swap", f"{suite}_task"])
    root = _bddl_root()
    return [name for name in candidates if (root / name).is_dir()]


def format_runtime_contract(suite: str, task_id: int) -> str:
    rows: list[str] = []
    for name in variant_suites(suite):
        contract = load_task_contract(name, task_id)
        if contract is None:
            rows.append(f"- {name}: BDDL unavailable; do not claim this variant is verified")
            continue
        targets = ", ".join(contract["target_nouns"]) or "(not parsed; inspect BDDL)"
        goal = contract.get("goal") or "(goal unavailable; inspect BDDL)"
        rows.append(
            f"- {name}: target={targets}; language={contract['language']!r}; goal={goal}"
        )
    if not rows:
        return "RUNTIME TASK CONTRACT: no BDDL contract found; do not infer a target from the base task."
    return "\n".join([
        "RUNTIME TASK/VARIANT CONTRACT (hard requirement):",
        "- The current suite's BDDL (:language ...) is authoritative.",
        "- Do not reuse base-suite nouns, filename-derived task.language, or hard-coded object prompts for *_swap or *_task.",
        "- Resolve one runtime TaskContext before perception, grasp, lift, transport, and release; every prompt and relation must use that same target.",
        "- If the package cannot select target nouns from the current BDDL, report the variant as unsupported instead of silently reusing the base target.",
        *rows,
    ])


def diagnose_target_mismatch(suite: str, task_id: int, diagnostics: dict[str, Any] | None,
                             *, contract: dict[str, Any] | None = None) -> str:
    """Return an actionable warning when rollout perception uses the wrong object."""
    if not diagnostics:
        return ""
    if contract is None:
        contract = load_task_contract(suite, task_id)
    if not contract:
        return ""
    expected = contract.get("target_nouns") or []
    observed = extract_observed_nouns(diagnostics)
    landmark_only = {"basket", "plate", "bowl", "drawer", "cabinet", "stove", "microwave"}
    observed_objects = [noun for noun in observed if noun not in landmark_only]
    runtime_language = str(diagnostics.get("language", ""))
    runtime_targets = extract_target_nouns(runtime_language)
    missing = [noun for noun in expected if not any(noun in item or item in noun for item in observed_objects)]
    language_mismatch = bool(
        expected and runtime_targets and not any(
            expected_noun in runtime_noun or runtime_noun in expected_noun
            for expected_noun in expected
            for runtime_noun in runtime_targets
        )
    )
    if not observed_objects and not language_mismatch:
        return ""
    if not missing and not language_mismatch:
        return ""
    return "\n".join([
        "VARIANT TARGET MISMATCH (hard failure; fix before tuning any phase):",
        f"- suite={suite} task_id={task_id}",
        f"- source={contract.get('bddl_path') or 'Gym task metadata'}",
        f"- expected language={contract['language']!r}",
        f"- runtime diagnostics language={diagnostics.get('language')!r}",
        f"- expected target nouns={expected}",
        f"- runtime language target nouns={runtime_targets}",
        f"- observed candidate/relation nouns={observed}",
        "- Fix runtime TaskContext/BDDL selection, perception noun queries, and grasp/release prompts so all phases use the expected target.",
        "- Do not spend the next round tuning phase behaviour while this mismatch remains.",
    ])


def diagnose_task_identity_mismatch(
    task_id: int,
    diagnostics: dict[str, Any] | None,
) -> str:
    """Return an explicit warning when code loads a different task identity."""
    if not diagnostics:
        return ""
    expected = diagnostics.get("expected_task_id")
    runtime = diagnostics.get("module_task_id")
    if expected is not None and runtime is not None:
        if expected == task_id and runtime == task_id and diagnostics.get("ok", True):
            return ""
        errors = diagnostics.get("errors") or []
        return "\n".join([
            "TASK IDENTITY MISMATCH (hard failure; fix before policy tuning):",
            f"- expected task_id={task_id}",
            f"- graph task_id={diagnostics.get('graph_task_id')}",
            f"- runtime config TASK_ID={runtime}",
            f"- module={diagnostics.get('module')!r}",
            f"- graph={diagnostics.get('graph_path')!r}",
            *[f"- error={error}" for error in errors],
            "- Do not change suite target nouns to hide a task-id mismatch.",
        ])
    runtime = diagnostics.get("task_id")
    if runtime is None or runtime == task_id:
        return ""
    return "\n".join([
        "TASK IDENTITY MISMATCH (hard failure; fix before policy tuning):",
        f"- expected task_id={task_id}",
        f"- runtime diagnostics task_id={runtime}",
        f"- runtime language={diagnostics.get('language')!r}",
        "- The task package loaded a different task than the evolution target.",
        "- Fix TASK_ID/task graph wiring first; do not change suite target nouns to hide it.",
    ])
