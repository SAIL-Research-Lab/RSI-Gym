"""Convert a task graph JSON into a Mermaid flowchart (markdown).

Works for both graph flavors in the graph library:
  * object-relative graph (``object_graph.py``) — has ``gates`` with
    metric/direction/threshold per action;
  * proprio graph (``graph.py``) — action/state chain without learned gates.

Usage::

    python -m harnesspai.memory.graph.to_mermaid --graph harnesspai/memory/graph/data/libero/libero_object/task0.json
    python -m harnesspai.memory.graph.to_mermaid --dir harnesspai/memory/graph/data/libero/libero_object --out graphs.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _gate_text(label: str, gates: dict) -> str:
    """Format the learned gate as a human-readable condition, or ''."""
    g = gates.get(label)
    if not g:
        return ""
    metric = g.get("metric", "")
    direction = g.get("direction", "")
    thr = g.get("threshold", 0.0)
    op = {"below": "<", "above": ">", "below_eq": "≤", "above_eq": "≥"}.get(direction, "?")
    # shorten metric names for readability
    short = {
        "ee_obj_dist": "ee↔obj",
        "obj_height": "obj_height",
        "obj_target_dist": "obj↔target",
        "proprio_dist_to_target": "proprio_dist",
    }.get(metric, metric)
    return f"{short} {op} {thr:.3f}"


def _safe_id(node_id: str) -> str:
    return node_id.replace("-", "_")


def graph_to_mermaid(graph: dict) -> str:
    """Render one graph dict to a Mermaid flowchart string."""
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    gates = graph.get("gates", {})
    task = graph.get("task", "graph")

    lines = [f"### {task}", "", "```mermaid", "flowchart LR"]

    # Node declarations with shapes.
    for n in nodes:
        nid = _safe_id(n["id"])
        label = n.get("label", n["id"])
        if n["type"] == "state":
            terminal = n.get("terminal", False)
            if terminal:
                lines.append(f"    {nid}((({label})))")
            else:
                lines.append(f"    {nid}([{label}])")
        else:  # action
            gate = _gate_text(label, gates)
            text = f"{label}<br/>{gate}" if gate else label
            lines.append(f"    {nid}[{text}]")

    # Edges.
    for e in edges:
        if len(e) != 2:
            continue
        lines.append(f"    {_safe_id(e[0])} --> {_safe_id(e[1])}")

    # Gate legend (object-relative graphs).
    if gates:
        lines.append("")
        lines.append("    %% gates (learned from successful demos)")
        for label, g in gates.items():
            lines.append(f"    %% {label}: {g.get('metric')} {g.get('direction')} "
                         f"{g.get('threshold', 0):.4f}  (n={g.get('n_demos')})")

    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="harnesspai.memory.graph.to_mermaid", description=__doc__)
    ap.add_argument("--graph", help="single graph.json to convert")
    ap.add_argument("--dir", help="convert every *.json in this directory")
    ap.add_argument("--out", help="write markdown here (default: stdout)")
    args = ap.parse_args(argv)

    graphs: list[dict] = []
    if args.dir:
        for p in sorted(Path(args.dir).glob("*.json")):
            try:
                graphs.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception as e:
                print(f"# skipped {p.name}: {e}")
    elif args.graph:
        graphs.append(json.loads(Path(args.graph).read_text(encoding="utf-8")))
    else:
        ap.error("give --graph or --dir")

    md = "# task graphs\n\n" + "\n".join(graph_to_mermaid(g) for g in graphs)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"wrote {args.out} ({len(graphs)} graphs)")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
