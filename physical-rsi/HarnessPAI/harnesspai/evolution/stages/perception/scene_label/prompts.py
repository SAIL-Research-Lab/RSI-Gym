"""Prompt templates for the scene-labeling Gemini pass.

``GEMINI_LABEL_PROMPT`` is sent with (a) the SUCCESS rollout video and (b) the
ready initial-frame image. Gemini watches the robot pick up the manipuland and
place it at the landmark, then returns one normalized bounding box per noun on
the initial frame — grounding the noun→object mapping in the DEMONSTRATED
ACTION rather than appearance alone (similar-looking cans like alphabet soup
vs cream cheese can't be told apart by appearance, but the grasp disambiguates).
"""

from __future__ import annotations

# {task} is the instruction; {nouns} is a comma-separated noun list.
# bbox is normalized [0,1] as [y1, x1, y2, x2] (top-left = (y1,x1)).
GEMINI_LABEL_PROMPT = """\
You are labeling objects in a robot manipulation scene. You are given:
  1. a VIDEO of a SUCCESSFUL rollout of the task; and
  2. an IMAGE of the INITIAL scene (before the robot manipulated anything).

TASK INSTRUCTION: {task}

Watch the video: the robot picks up the manipuland object and places it at the
landmark. The object the robot PICKS UP is the manipuland noun; where it PLACES
it (or opens/closes/pushes it) is the landmark noun. USE THE ACTION YOU OBSERVE
to identify the correct objects — do NOT guess by appearance alone. Many objects
look alike (e.g. similar food cans, identical drawers); the grasp/placement
action is what disambiguates which is which.

For EACH noun below, return a tight bounding box on the INITIAL-frame IMAGE
(attached), in normalized [0,1] coordinates as [y1, x1, y2, x2]
((y1,x1)=top-left, y=row axis 0=top, x=column axis 0=left). The nouns are:
  {nouns}

Rules:
  - Box the object on the INITIAL image (the attached still), NOT a later frame.
  - Make the box tightly hug the object, not the whole table/scene.
  - If a noun refers to a part of a larger object (e.g. "middle drawer" of a
    cabinet, "top drawer"), box ONLY that part, not the whole cabinet.
  - The manipuland noun = the object picked up in the video. The landmark noun
    = the place target / container / actuated part. A noun not present in the
    initial scene and never acted on -> "visible": false, "bbox": null.
  - Return ONE entry per input noun, in the SAME ORDER as the noun list.

Return STRICT JSON only (no markdown fences, no prose):
{{
  "labels": [
    {{"noun": "<noun>", "bbox": [y1, x1, y2, x2], "visible": true, "note": "short"}},
    ...
  ]
}}
"""


# Round 2: label ONE task-perturbed noun on a task's image, using a reference
# crop of that same object from the task where it is the BASE manipuland
# (grasp-grounded in round 1). {task} is the instruction; {noun} the object;
# {ref_block} is either a reference-image instruction or an appearance-only fallback.
GEMINI_REF_LABEL_PROMPT = """\
Find ONE object in the TARGET image and return its bounding box.

TASK: {task}
OBJECT TO FIND: {noun}

{ref_block}

The TARGET image is the initial scene to label. Return a tight box in normalized
[0,1] coordinates as [y1, x1, y2, x2] ((y1,x1)=top-left, y=row 0=top, x=col 0=left).
If the object is NOT present in the TARGET image, set "visible": false and "bbox": null.

Return STRICT JSON only (no markdown fences, no prose):
{{
  "noun": "{noun}",
  "bbox": [y1, x1, y2, x2],
  "visible": true,
  "note": "short"
}}
"""

_REF_BLOCK = (
    "REFERENCE: the second image is a cropped example of '{noun}' (correctly "
    "identified elsewhere by the grasp action). Find the SAME object in the "
    "TARGET image and box it. Match by appearance (same object model).")
_NO_REF_BLOCK = (
    "Identify the '{noun}' in the TARGET image by its appearance and position "
    "(e.g. for a drawer, box the matching drawer level).")


def ref_label_prompt(task: str, noun: str, has_ref: bool) -> tuple[str, str]:
    """Return (full_prompt_text, ref_block) for the round-2 reference label call."""
    block = (_REF_BLOCK if has_ref else _NO_REF_BLOCK).format(noun=noun)
    return GEMINI_REF_LABEL_PROMPT.format(task=task, noun=noun, ref_block=block), block
