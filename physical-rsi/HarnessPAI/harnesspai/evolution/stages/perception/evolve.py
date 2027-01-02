"""Evolve one task's perception with codex from verification failures.

Two evolution surfaces:

  * ``evolve_prompts`` — codex edits the task's ``prompts.json`` (Molmo/SAM query
    phrasings). Used for the text-prompt path.
  * ``evolve_perceive_code`` — codex GENERATES/edits a task-specific
    ``perceive_taskN.py`` whose `perceive()` function localizes every task object
    with SAM3 + Molmo only (look-alikes: Molmo points at the instance by name,
    SAM3 segments at that point — no colour/size thresholds, no VLM at runtime).
    Syntax-checked + rolled back on failure.

Both wrap ``harnesspai.agents.codex.run_codex``; codex writes to the real filesystem,
so after the call we re-read from disk.
"""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from typing import Any

from harnesspai.agents.codex import run_codex
from harnesspai.evolution.stages.perception.prompts import (
    CODEX_EVOLVE_PROMPT,
    CODEX_GEN_CODE_PROMPT,
    CODEX_SUMMARIZE_SKILL_PROMPT,
    CODEX_VERIFY_EVOLVE_PROMPT,
)

from harnesspai import config

_REPO = config.ROOT


# helpers importable by generated perceive_taskN.py (advertised to codex)
_IMPORTABLE_UTILS = [
    "_mask_centroid_in(mask) -> (x,y)  # a pixel inside the mask near its centroid",
    "_mask_bbox(mask) -> (x0,y0,x1,y1)",
    "_mask_to_crop(frame_rgb, mask, pad=12) -> PIL.Image",
    "_point_in_mask(point, mask) -> bool",
    "_iou(a, b) -> float",
    "_ground_single(frame_rgb, pil, name, molmo_phrases, sam_phrases, *, sam_text_fn, "
    "molmo_fn, located_min_score, persist_cache=None, is_persistent=False) -> dict  "
    "# for non-look-alike nouns; you choose located_min_score",
    "_split_rel_key(key) -> (obj, relation, landmark)",
]


def _format_failures(failures: list[dict[str, Any]]) -> str:
    lines = []
    for f in failures:
        lines.append(f"  - [{f['kind']}] {f['target']}: {f.get('reason','(no reason)')}")
    return "\n".join(lines) if lines else "  (none)"


def _format_hit_stats(hit_stats: dict[str, dict[str, list[int]]] | None) -> str:
    """Render {object: {phrasing: [hits, total]}} as readable lines for codex."""
    if not hit_stats:
        return "  (no hit data yet)"
    lines = []
    for obj, phrases in hit_stats.items():
        parts = []
        for phrase, ht in sorted(phrases.items(), key=lambda kv: -kv[1][0]):
            hits, total = ht[0], ht[1]
            parts.append(f'"{phrase}" {hits}/{total}')
        lines.append(f"  - {obj}: " + "; ".join(parts))
    return "\n".join(lines) if lines else "  (no hit data yet)"


def evolve_prompts(
    prompts_path: Path,
    task_language: str,
    failures: list[dict[str, Any]],
    *,
    hit_stats: dict[str, dict[str, list[int]]] | None = None,
    codex_model: str | None = None,
    cwd: Path | None = None,
    timeout_s: float = 300.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run one codex editing turn on ``prompts.json``. Returns the reloaded dict.

    ``prompts_path`` must already exist (seeded). codex may only edit that file.
    ``hit_stats`` maps object -> {phrasing: [hits, total]} so codex can prune to
    the highest-hit-rate candidates (<= 5 per list).
    """
    prompts_path = Path(prompts_path)
    cwd = Path(cwd or _REPO)
    current = prompts_path.read_text(encoding="utf-8")
    rel_path = prompts_path.resolve()

    prompt = CODEX_EVOLVE_PROMPT.format(
        task=task_language,
        failures=_format_failures(failures),
        hit_stats=_format_hit_stats(hit_stats),
        current=current,
        prompts_path=str(rel_path),
    )

    # codex needs the prompts.json dir writable; it's under cwd already, but pass
    # it explicitly as an extra writable dir to be safe.
    result = asyncio.run(run_codex(
        prompt,
        cwd=cwd,
        model=codex_model,
        sandbox="workspace-write",
        add_dirs=[str(prompts_path.parent.resolve())],
        ephemeral=True,
        timeout_s=timeout_s,
        verbose=verbose,
    ))

    # reload whatever codex wrote (fall back to the pre-edit content on parse fail)
    try:
        new_prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        if verbose:
            print(f"[evolve] prompts.json unreadable after codex ({e}); keeping previous")
        new_prompts = json.loads(current)

    return {
        "prompts": new_prompts,
        "codex_ok": result.get("ok", False),
        "codex_msg": result.get("last_text", ""),
    }


def _validate_code(code_path: Path) -> tuple[bool, str]:
    """Syntax + importability check for a generated perceive_taskN.py.

    Returns (ok, msg). ok=True means the file parses AND imports cleanly AND
    exposes a ``perceive`` callable. On failure msg says why.
    """
    try:
        src = code_path.read_text(encoding="utf-8")
    except OSError as e:
        return False, f"unreadable: {e}"
    try:
        ast.parse(src)
    except SyntaxError as e:
        return False, f"syntax error: {e}"
    # import cleanly? use a throwaway module name under a unique key
    import importlib.util
    modname = f"_perceive_task_check_{abs(hash(str(code_path)))}"
    spec = importlib.util.spec_from_file_location(modname, code_path)
    if spec is None or spec.loader is None:
        return False, "could not build module spec"
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:  # noqa: BLE001
        return False, f"import failed: {e}"
    if not callable(getattr(mod, "perceive", None)):
        return False, "no `perceive` callable exposed"
    return True, "ok"


def evolve_perceive_code(
    code_path: Path,
    task_language: str,
    nouns: list[str],
    relations: list[dict[str, Any]],
    *,
    failures: list[dict[str, Any]] | None = None,
    expert_desc: str = "",
    variant_targets: list[dict[str, Any]] | None = None,
    image_paths: list[Path] | None = None,
    codex_model: str | None = None,
    cwd: Path | None = None,
    timeout_s: float = 420.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generate (or evolve) a task-specific ``perceive_taskN.py`` with codex.

    First call (``failures`` None / file absent): codex writes the file from
    scratch, with ``expert_desc`` (which object is which) as reference knowledge.
    Subsequent calls: codex rewrites it from the failure feedback.

    ``image_paths`` attaches images (ready-frame, labeled.png) to the codex call
    via ``-i`` so codex can SEE the actual scene — what each object looks like,
    whether SAM3 / Molmo are missing it.

    The file is syntax-checked + import-checked after codex writes it; if it
    fails, the previous version is restored (rollback) and the error is returned.
    Returns ``{{ok, code_path, msg, rolled_back}}``.
    """
    code_path = Path(code_path)
    cwd = Path(cwd or _REPO)
    code_path.parent.mkdir(parents=True, exist_ok=True)
    previous = code_path.read_text(encoding="utf-8") if code_path.is_file() else ""

    rels_str = ", ".join(f"{r['obj']} {r['relation']} {r['landmark']}"
                         for r in relations) or "(none)"
    # expert description: noun->appearance (e.g. "alphabet soup can (blue can)")
    exp_str = expert_desc.strip() or "(no expert description available)"
    # trim expert to the most informative parts (action chain + appearance cues)
    if len(exp_str) > 1500:
        exp_str = exp_str[:1500] + "\n... (truncated)"
    # variant targets: base/swap/task instructions + nouns for this task, so codex
    # writes ONE code file that handles all three (the code adapts to which nouns
    # the passed `prompts` asks for).
    if variant_targets:
        vt_str = json.dumps(variant_targets, ensure_ascii=False, indent=2)
    else:
        vt_str = "(no variant info; handle the single instruction given)"

    failures_clause = ""
    if failures:
        failures_clause = (
            "EVOLUTION ROUND. The current code ran on 16 episodes and a Gemini "
            "verifier judged these items FAILED (the ONLY success criterion is: "
            "Gemini marks every noun AND relation as pass on ALL 16 episodes). "
            "Fix exactly these failures — keep everything that already passes. "
            "Do NOT chase perfection beyond making these failures pass.\n\n"
            "FAILED ITEMS (kind / target / verifier reason / failing episodes):\n"
            + _format_failures(failures)
            + "\n\nThe current file is on disk at the code_path below — read it, "
              "patch ONLY what causes the failures above, then STOP. Do not "
              "rewrite working logic.")
    else:
        failures_clause = (
            "FIRST GENERATION — no prior code. Write the file from scratch using "
            "the scene label + expert description above. "
            "The success criterion is: a Gemini verifier marks every noun AND "
            "relation as pass on ALL 16 episodes.")

    prompt = CODEX_GEN_CODE_PROMPT.format(
        task=task_language,
        nouns=", ".join(nouns),
        relations=rels_str,
        expert_desc=exp_str,
        variant_targets=vt_str,
        utils="\n".join(f"  - {u}" for u in _IMPORTABLE_UTILS),
        code_path=str(code_path.resolve()),
        failures_clause=failures_clause,
    )

    # attach images (ready-frame, labeled.png) so codex can SEE the scene
    extra_args: list[str] = []
    valid_imgs = [str(Path(p).resolve()) for p in (image_paths or [])
                  if Path(p).is_file()]
    if valid_imgs:
        extra_args = ["-i", *valid_imgs]

    result = asyncio.run(run_codex(
        prompt,
        cwd=cwd,
        model=codex_model,
        sandbox="workspace-write",
        add_dirs=[str(code_path.parent.resolve())],
        ephemeral=True,
        timeout_s=timeout_s,
        verbose=verbose,
        extra_args=extra_args,
        prompt_first=bool(extra_args),  # -i is variadic; prompt must precede it
    ))

    # validate what codex wrote; roll back on failure
    ok, msg = _validate_code(code_path) if code_path.is_file() else (False, "file not written")
    rolled_back = False
    if not ok:
        if previous:
            code_path.write_text(previous, encoding="utf-8")
            rolled_back = True
        return {"ok": False, "code_path": str(code_path),
                "msg": f"validation failed ({msg}); rolled back",
                "rolled_back": rolled_back, "codex_ok": result.get("ok", False),
                "codex_msg": result.get("last_text", "")[:300]}
    return {"ok": True, "code_path": str(code_path), "msg": msg,
            "rolled_back": False, "codex_ok": result.get("ok", False),
            "codex_msg": result.get("last_text", "")[:300]}


def _extract_verdict_block(text: str) -> dict[str, Any] | None:
    """Extract the verdict JSON block from codex's response (before the code edit).

    codex is asked to output the verdict JSON FIRST. We parse the first {...}
    that contains a "verdicts" key.
    """
    import json
    import re

    if not text:
        return None

    for match in re.finditer(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "verdicts" in obj:
            return obj

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "verdicts" in obj:
            return obj
    return None


def _codex_response_text(result: dict[str, Any]) -> str:
    all_text = result.get("all_text")
    if isinstance(all_text, str) and all_text.strip():
        return all_text

    agent_texts = result.get("agent_texts")
    if isinstance(agent_texts, list):
        texts = [text for text in agent_texts if isinstance(text, str) and text.strip()]
        if texts:
            return "\n\n".join(texts)

    texts: list[str] = []
    for event in result.get("events", []) or []:
        if not isinstance(event, dict):
            continue
        item = event.get("item")
        if (event.get("type") == "item.completed"
                and isinstance(item, dict)
                and item.get("type") == "agent_message"):
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text)
    if texts:
        return "\n\n".join(texts)

    last_text = result.get("last_text", "")
    return last_text if isinstance(last_text, str) else ""


def verify_and_evolve(
    code_path: Path,
    task_language: str,
    nouns: list[str],
    relations: list[dict[str, Any]],
    *,
    ep_summaries: list[dict[str, Any]],
    expert_desc: str = "",
    variant_targets: list[dict[str, Any]] | None = None,
    base_images: list[Path] | None = None,
    codex_model: str | None = None,
    cwd: Path | None = None,
    timeout_s: float = 600.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """codex batch-verifies all eps by looking at overlays, then evolves the code.

    One codex call replaces N per-ep Gemini verify calls. codex receives all
    episode overlays (+ labeled image), judges each pass/fail, AND rewrites the
    code to fix failures. Returns {ok, verdicts, rolled_back, msg}.

    ``ep_summaries`` is [{variant, ep, task, overlay, nouns}] — overlay paths are
    attached as images via ``-i``. ``base_images`` (ready-frame + labeled.png)
    are appended after the overlays.
    """
    import json
    code_path = Path(code_path)
    cwd = Path(cwd or _REPO)
    code_path.parent.mkdir(parents=True, exist_ok=True)
    previous = code_path.read_text(encoding="utf-8") if code_path.is_file() else ""

    exp_str = (expert_desc.strip() or "(none)")[:1200]
    vt_str = json.dumps(variant_targets, ensure_ascii=False, indent=2)[:1200] if variant_targets else "(none)"
    es_str = json.dumps(ep_summaries, ensure_ascii=False, indent=2)

    prompt = CODEX_VERIFY_EVOLVE_PROMPT.format(
        n_eps=len(ep_summaries),
        ep_summaries=es_str,
        expert_desc=exp_str,
        variant_targets=vt_str,
        code_path=str(code_path.resolve()),
    )

    # attach all overlay images + base images (labeled, ready-frame)
    img_paths: list[str] = []
    for s in ep_summaries:
        op = s.get("overlay")
        if op and Path(op).is_file():
            img_paths.append(str(Path(op).resolve()))
    for b in (base_images or []):
        if Path(b).is_file():
            img_paths.append(str(Path(b).resolve()))
    extra_args = ["-i", *img_paths] if img_paths else []

    result = asyncio.run(run_codex(
        prompt, cwd=cwd, model=codex_model, sandbox="workspace-write",
        add_dirs=[str(code_path.parent.resolve())], ephemeral=True,
        timeout_s=timeout_s, verbose=verbose,
        extra_args=extra_args, prompt_first=bool(extra_args),
    ))

    # parse verdict block from codex's text response
    verdicts: list[dict[str, Any]] = []
    response_text = _codex_response_text(result)
    vb = _extract_verdict_block(response_text)
    if vb:
        verdicts = vb.get("verdicts", []) or []

    # validate the rewritten code; roll back on failure
    code_ok, msg = _validate_code(code_path) if code_path.is_file() else (False, "file not written")
    rolled_back = False
    if not code_ok:
        if previous:
            code_path.write_text(previous, encoding="utf-8")
            rolled_back = True
    verdicts_ok = len(verdicts) == len(ep_summaries)
    if code_ok and not verdicts_ok:
        msg = f"verdict coverage {len(verdicts)}/{len(ep_summaries)}"
    return {"ok": code_ok and verdicts_ok, "verdicts": verdicts,
            "rolled_back": rolled_back,
            "msg": msg, "codex_ok": result.get("ok", False),
            "codex_msg": result.get("last_text", "")[:300]}


def summarize_to_skill(
    code_path: Path,
    skill_path: Path,
    task_language: str,
    nouns: list[str],
    relations: list[dict[str, Any]],
    *,
    expert_desc: str = "",
    variant_targets: list[dict[str, Any]] | None = None,
    codex_model: str | None = None,
    cwd: Path | None = None,
    timeout_s: float = 420.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """After convergence, codex generalizes the task-specific code into a skill.

    Reads the converged ``perceive_taskN.py`` and writes a task-agnostic skill
    module into the skill library at ``skill_path``. The skill captures the
    reusable strategy (shape queries + identification method) so future tasks can
    import it instead of re-evolving from scratch.
    """
    code_path = Path(code_path)
    skill_path = Path(skill_path)
    cwd = Path(cwd or _REPO)
    skill_path.parent.mkdir(parents=True, exist_ok=True)

    rels_str = ", ".join(f"{r['obj']} {r['relation']} {r['landmark']}"
                         for r in relations) or "(none)"
    prompt = CODEX_SUMMARIZE_SKILL_PROMPT.format(
        task=task_language,
        nouns=", ".join(nouns),
        relations=rels_str,
        variant_targets=json.dumps(variant_targets or [], ensure_ascii=False)[:800],
        expert_desc=(expert_desc.strip() or "(none)")[:800],
        code_path=str(code_path.resolve()),
        skill_path=str(skill_path.resolve()),
    )

    result = asyncio.run(run_codex(
        prompt, cwd=cwd, model=codex_model, sandbox="workspace-write",
        add_dirs=[str(skill_path.parent.resolve())], ephemeral=True,
        timeout_s=timeout_s, verbose=verbose,
    ))

    # validate the skill module
    ok, msg = _validate_skill(skill_path) if skill_path.is_file() else (False, "file not written")
    return {"ok": ok, "skill_path": str(skill_path), "msg": msg,
            "codex_ok": result.get("ok", False),
            "codex_msg": result.get("last_text", "")[:300]}


def _validate_skill(skill_path: Path) -> tuple[bool, str]:
    """Check a generated skill module parses + imports cleanly."""
    try:
        src = skill_path.read_text(encoding="utf-8")
    except OSError as e:
        return False, f"unreadable: {e}"
    try:
        ast.parse(src)
    except SyntaxError as e:
        return False, f"syntax error: {e}"
    import importlib.util
    modname = f"_skill_check_{abs(hash(str(skill_path)))}"
    spec = importlib.util.spec_from_file_location(modname, skill_path)
    if spec is None or spec.loader is None:
        return False, "could not build module spec"
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:  # noqa: BLE001
        return False, f"import failed: {e}"
    return True, "ok"
