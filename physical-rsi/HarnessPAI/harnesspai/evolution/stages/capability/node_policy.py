"""Front program: let Codex decide which graph nodes are *recorded*.

The user's hard requirement: which action nodes "need to be recorded" for prompt
splitting must NOT be hard-coded. Instead this module hands every graph under
``memory/graph/data/libero/libero_10`` to Codex (read-only) and asks it to classify each
distinct ``phase_type`` as ``keep`` (a fine / semantic manipulation action such as
grasp / place / turn_on / close) or ``drop`` (a transition such as approach / lift
/ transport / perceive).

The verdict is cached to ``node_policy.json`` next to this file so downstream
splitting reads it instead of re-querying the model, and so a human can review /
override it. This is the single source of truth for "which nodes matter".

Run (in the ``core`` env, with ``~/.codex/config.toml`` set up)::

    python -m harnesspai.evolution.stages.capability.cli classify
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from harnesspai import config
from harnesspai.agents.codex import run_codex

# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
_HERE = Path(__file__).resolve().parent
_GRAPH_ROOT = config.GRAPH_LIBRARY_DIR
# Default graph library for step 1 (libero_10). Not welded in: `classify` /
# `aggregate` take --graph-dir so another benchmark's graphs slot in unchanged.
GRAPH_DIR = _GRAPH_ROOT / "libero" / "libero_10"
# Policy cache is per-graph-library, keyed by the graph dir's parent/name, so
# switching benchmarks does not clobber a prior verdict.
POLICY_PATH = _HERE / "node_policy.json"


def graph_dir_for(benchmark: str, suite: str) -> Path:
    """`memory/graph/data/<benchmark>/<suite>` — e.g. ("libero","libero_10")."""
    return _GRAPH_ROOT / benchmark / suite


def policy_path_for(graph_dir: Path) -> Path:
    """Distinct cache file per graph library (…/node_policy_<parent>_<name>.json).
    The libero_10 default keeps the plain ``node_policy.json`` name."""
    if graph_dir == GRAPH_DIR:
        return POLICY_PATH
    tag = f"{graph_dir.parent.name}_{graph_dir.name}".replace("/", "_")
    return _HERE / f"node_policy_{tag}.json"

# Action nodes are classified by their FULL label (e.g. "grasp_alphabet_soup",
# "open_middle_drawer", "release_butter"). No verb / prefix list is maintained:
# the SDK sees every distinct label and classifies each, so a new verb (open,
# release, ...) needs NO code change. ``kept_nodes`` (graph_split) matches a
# node against the policy's own keys, which handles both label-keyed and
# verb-keyed policies automatically.


# --------------------------------------------------------------------------- #
# collect distinct action labels across all task graphs
# --------------------------------------------------------------------------- #
def _iter_graphs(graph_dir: Path = GRAPH_DIR):
    for p in sorted(graph_dir.glob("task*.json")):
        yield p, json.loads(p.read_text(encoding="utf-8"))


def collect_action_labels(graph_dir: Path = GRAPH_DIR) -> dict[str, list[str]]:
    """Return ``{label: [up to 3 example task names]}`` over every action node in
    ``graph_dir``. These distinct labels are exactly what the SDK classifies."""
    out: dict[str, list[str]] = {}
    for p, g in _iter_graphs(graph_dir):
        task = g.get("task", p.stem)
        for n in g.get("nodes", []):
            if n.get("type") != "action":
                continue
            lab = n["label"]
            out.setdefault(lab, [])
            if task not in out[lab] and len(out[lab]) < 3:
                out[lab].append(task)
    return out


def _sample_sequences(k: int = 3, graph_dir: Path = GRAPH_DIR) -> list[dict]:
    """A few full action-label sequences as context for the classifier."""
    seqs: list[dict] = []
    for p, g in _iter_graphs(graph_dir):
        labels = [n["label"] for n in g.get("nodes", [])
                  if n.get("type") == "action"]
        seqs.append({"task": g.get("task", p.stem), "action_sequence": labels})
        if len(seqs) >= k:
            break
    return seqs


# --------------------------------------------------------------------------- #
# prompt + SDK call
# --------------------------------------------------------------------------- #
def build_classify_prompt(action_labels: dict[str, list[str]],
                          sample_sequences: list[dict]) -> str:
    label_lines = "\n".join(
        f"  - {lab}   (in: {', '.join(examples[:2])})"
        for lab, examples in sorted(action_labels.items())
    )
    seq_lines = "\n".join(
        f"  - {s['task']}: {' -> '.join(s['action_sequence'])}"
        for s in sample_sequences
    )
    return f"""You are classifying robot action-graph nodes for a manipulation
harness. Each task graph is a chain of action nodes labelled ``<verb>_<object>``
(e.g. grasp_alphabet_soup, open_middle_drawer, turn_on_stove, release_butter).
For each DISTINCT label below, decide whether it is a **fine / semantic
manipulation action** that should be RECORDED as a step in a natural-language
plan (``keep``), or a **low-level transition / helper** to DROP (``drop``).

Guidance (decide yourself, do not just echo this): actions that change what the
gripper is holding or the world state — grasping an object, placing/putting it
down or into a target, opening a drawer, turning something on, closing a door —
are the semantic steps a person would say out loud. Pure motion phases (moving
toward, lifting straight up, carrying across) and perception steps are
transitions.

The distinct action labels found across the graphs:
{label_lines}

A few full action sequences for context:
{seq_lines}

Return ONLY a single JSON object, no prose, of the exact form:
{{
  "policy": {{ "<label>": "keep" | "drop", ... }},
  "reasons": {{ "<label>": "<one short sentence>", ... }}
}}
Every label listed above MUST appear as a key in both "policy" and "reasons".
"""


def _parse_policy_json(text: str) -> dict:
    """Extract the JSON object from the model output (tolerates code fences)."""
    text = text.strip()
    # strip ```json ... ``` fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        # grab the outermost {...}
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start:end + 1]
    obj = json.loads(text)
    if "policy" not in obj or not isinstance(obj["policy"], dict):
        raise ValueError(f"classifier output missing 'policy' dict: {obj!r}")
    return obj


async def classify_via_sdk(*, model: str | None = None, write: bool = True,
                           graph_dir: Path = GRAPH_DIR) -> dict:
    """Ask Codex (read-only) to classify action labels; optionally cache to disk."""
    action_labels = collect_action_labels(graph_dir)
    seqs = _sample_sequences(graph_dir=graph_dir)
    prompt = build_classify_prompt(action_labels, seqs)
    result = await run_codex(prompt, cwd=config.ROOT, model=model,
                             sandbox="read-only", verbose=True)
    text = result.get("last_text", "")
    if not text:
        raise RuntimeError("classifier returned no text; check ~/.codex/config.toml")
    obj = _parse_policy_json(text)

    # Validate coverage: every collected label must be classified.
    missing = set(action_labels) - set(obj["policy"])
    if missing:
        raise ValueError(f"classifier did not classify: {sorted(missing)}")

    obj.setdefault("reasons", {})
    obj["labels_seen"] = {k: v for k, v in sorted(action_labels.items())}
    out_path = policy_path_for(graph_dir)
    if write:
        out_path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        print(f"[node-policy] wrote {out_path}", flush=True)
        for pt, verdict in sorted(obj["policy"].items()):
            reason = obj["reasons"].get(pt, "")
            print(f"  {pt:12s} {verdict:5s} {reason}", flush=True)
    return obj


def load_policy(graph_dir: Path = GRAPH_DIR) -> dict:
    """Load the cached node policy; raise a helpful error if classify not run."""
    path = policy_path_for(graph_dir)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m harnesspai.evolution.stages.capability.cli "
            f"classify` first to generate the node policy.")
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="harnesspai.evolution.stages.capability.classify",
                                 description="Classify graph node phase types via Codex")
    ap.add_argument("--model", default=None, help="override Codex model")
    ap.add_argument("--graph-dir", default=None,
                    help="graph library dir (default: libero/libero_10)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the classify prompt and exit (no agent call)")
    args = ap.parse_args(argv)

    graph_dir = Path(args.graph_dir) if args.graph_dir else GRAPH_DIR
    if args.dry_run:
        labels = collect_action_labels(graph_dir)
        print(build_classify_prompt(labels, _sample_sequences(graph_dir=graph_dir)))
        return 0
    asyncio.run(classify_via_sdk(model=args.model, graph_dir=graph_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
