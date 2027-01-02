"""Prompt for graph-guided expert understanding.

Sent to Gemini (configs/models.yaml ``vlm``) along with the expert video
(``video_url``). Gemini is given the graph's action-node sequence and asked to
describe what the expert does at each node, producing a markdown report
aligned to the graph. The graph anchors the understanding so later rollout
comparison (the ``1_capability`` stage) can diff per-node.
"""

from __future__ import annotations

# {task} = task language; {node_table} = a numbered list of the graph's
# manipulation action nodes (id + label); {full_chain} = the full node chain
# for context.
EXPERT_UNDERSTAND_PROMPT = """\
You are watching an EXPERT robot manipulation demonstration video. A graph of \
the task has already been designed: it lists the manipulation actions the \
expert is expected to perform, in order. Your job is to watch the video and \
describe what the expert ACTUALLY does at each graph action node.

TASK: {task}

The graph's full node chain (states and actions, in order):
{full_chain}

The manipulation action nodes you must describe (in order):
{node_table}

For EACH manipulation action node above, write a markdown section describing \
that phase of the expert video:
  - What the robot end-effector does (move toward / close gripper / lift / \
transport / place / open / close / turn on / push / ...).
  - The object(s) involved and how they move or change.
  - The gripper state (open, closing, closed, opening).
  - Rough timing within the video (e.g. "first ~15% of the clip", "around the \
middle").
  - Whether the expert's action matches the node's label; note any deviation.

Be objective and concrete — describe only what you see. No assumptions, no code.

Output STRICT markdown of this form and nothing else:

## a0: <label>
<description>

## a1: <label>
<description>

... (one section per manipulation action node, in the given order) ...

### Summary
<one-paragraph summary of how the expert execution maps onto the graph>
"""
