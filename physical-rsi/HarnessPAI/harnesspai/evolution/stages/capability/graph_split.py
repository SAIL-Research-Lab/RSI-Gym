"""Stage B helper: split a task's original prompt into scoped sub-prompts using
the already-built graph + the Codex node policy (``node_policy.json``).

Which node labels are RECORDED is NOT hard-coded here — it is read from
``node_policy.load_policy()`` (produced by the ``classify`` front program, keyed
by the full action label). This module only:

  * filters the graph's action nodes to the ``keep`` labels (``kept_nodes``),
  * turns each kept node into an imperative phrase, in graph natural order.

The phrasing itself is done by Codex (``split_via_sdk``) so the model picks
the verb / preposition / wording; ``split_rule_based`` is a deterministic Python
fallback and the smoke-test baseline.

No verb / prefix list is maintained anywhere — new verbs (open, release, ...)
flow through unchanged because classify + split both key off the raw label.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# Target labels that are CONTAINERS → "put X in Y"; everything else is a surface
# → "put X on Y". Labels come from the graph subtasks' ``target_label``.
_IN_TARGETS = {"basket", "microwave", "microwave_door", "drawer",
               "caddy", "cabinet_drawer"}


def _label_text(label: str) -> str:
    """'alphabet_soup' -> 'alphabet soup'."""
    return label.replace("_", " ").strip()


def kept_nodes(graph: dict, policy: dict) -> list[dict]:
    """Action nodes (graph natural order) the policy says keep.

    ``policy`` is the parsed node_policy.json (has a ``policy`` dict). A node's
    label is matched against the policy keys: first an exact match (a label-keyed
    policy), then the LONGEST policy key that prefixes the label (a verb-keyed
    policy, e.g. key "open" matches "open_middle_drawer"). The prefix set is the
    policy's OWN keys — nothing is hard-coded. Nodes with no matching key are
    dropped (fail-closed).
    """
    verdicts = policy.get("policy", policy)  # tolerate a bare {label: verdict}
    keys = sorted(verdicts.keys(), key=len, reverse=True)  # longest first
    out: list[dict] = []
    for n in graph.get("nodes", []):
        if n.get("type") != "action":
            continue
        label = n["label"]
        v = verdicts.get(label)
        if v is None:
            for k in keys:
                if label == k or label.startswith(k + "_"):
                    v = verdicts[k]
                    break
        if v == "keep":
            out.append({"id": n["id"], "label": label})
    return out


def _phrase_for(node: dict, graph: dict) -> str:
    """Deterministic phrase for one kept node (the rule baseline).

    Fully automatic and never broken: just turn the label into words
    ("grasp_alphabet_soup" -> "grasp alphabet soup", "open_middle_drawer" ->
    "open middle drawer"). It does NOT try to pick prepositions or insert "the",
    because doing that right needs the verb — and the whole point is no verb list
    is maintained. The SDK split (``split_via_sdk``) is the primary path and
    produces the polished phrases; this is only the offline fallback.
    """
    return _label_text(node["label"])


def split_rule_based(graph: dict, policy: dict) -> list[str]:
    """Pure-Python split: kept nodes in graph order -> imperative phrases."""
    return [_phrase_for(n, graph) for n in kept_nodes(graph, policy)]


# --------------------------------------------------------------------------- #
# SDK-driven split
# --------------------------------------------------------------------------- #
def build_split_prompt(task_language: str, graph: dict, kept: list[dict],
                       policy: dict) -> str:
    """Prompt Codex to emit the scoped sub-prompt list for one task."""
    node_lines = "\n".join(f"  {n['label']}" for n in kept)
    sub_lines = ""
    if graph.get("subtasks"):
        sub_lines = "\nThe task's subtasks (object -> target labels, for place phrasing):\n"
        for s in graph["subtasks"]:
            sub_lines += f"  {s.get('object_label', '')} -> {s.get('target_label', '')}\n"
    in_targets = ", ".join(sorted(_IN_TARGETS))
    return f"""Split ONE robot manipulation task's instruction into a list of scoped,
imperative sub-instructions — one per RECORDED action node below, in the given
order. Each node label is ``<verb>_<object>`` (underscores are word separators).

Original task instruction:
  {task_language!r}

The recorded action nodes (transitions like approach/lift/transport/perceive are
ALREADY removed), in execution order:
{node_lines}
{sub_lines}
Turn each node into exactly ONE short imperative phrase. Put "the" before objects
and targets. For place/put nodes, use "in" when the target is a container
({in_targets}); otherwise "on". Replace underscores with spaces in every label.
Keep the node order exactly.

Return ONLY a JSON array of strings, e.g.
["grasp the alphabet soup", "put the alphabet soup in the basket"]
"""


def _parse_phrase_list(text: str) -> list[str]:
    """Extract a JSON array of strings from model output (tolerates fences)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\[.*\])\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end != -1 and end > start:
            text = text[start:end + 1]
    arr = json.loads(text)
    if not isinstance(arr, list) or not all(isinstance(x, str) for x in arr):
        raise ValueError(f"split output is not a JSON array of strings: {arr!r}")
    return [x.strip() for x in arr]


async def split_via_sdk(task_language: str, graph: dict, policy: dict,
                        *, model: str | None = None) -> list[str]:
    """Ask Codex (read-only) to produce the scoped sub-prompt list; validate length."""
    from harnesspai import config
    from harnesspai.agents.codex import run_codex

    kept = kept_nodes(graph, policy)
    if not kept:
        return []
    prompt = build_split_prompt(task_language, graph, kept, policy)
    result = await run_codex(prompt, cwd=config.ROOT, model=model,
                             sandbox="read-only", verbose=True)
    text = result.get("last_text", "")
    if not text:
        raise RuntimeError("split_via_sdk got no text; check ~/.codex/config.toml")
    phrases = _parse_phrase_list(text)
    if len(phrases) != len(kept):
        raise ValueError(f"SDK returned {len(phrases)} phrases for {len(kept)} "
                         f"kept nodes: {phrases!r}")
    return phrases


def load_graph(task_id: int, graph_dir: Path | None = None) -> dict:
    from harnesspai.evolution.stages.capability.node_policy import GRAPH_DIR
    graph_dir = graph_dir or GRAPH_DIR
    path = graph_dir / f"task{task_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))
