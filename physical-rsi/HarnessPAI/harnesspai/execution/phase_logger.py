"""Per-phase frame-range logger for code_library standalone scripts.

code_library phase scripts (``task*_ref/placer.py``) drive the sim directly and
keep a ``replay`` list of RGB frames they will later write to mp4. Unlike the
``env.step(program)`` world they have no ``@traced`` frame anchors, so to slice
media by graph node we instrument each phase call to record the ``replay`` list
index at entry/exit. The resulting ``phase_frames.json`` maps each phase label
to a ``[start, end)`` frame range that ``media_slicer`` cuts on.

Usage in a placer/runner::

    from harnesspai.execution.phase_logger import PhaseFrameLogger

    class GraspPlacer(...):
        def run(self, ...):
            self._pfl = PhaseFrameLogger()
            ...
            self._pfl.mark("approach"); self.approach(...); self._pfl.close("approach")
            self._pfl.mark("grasp");    self.grasp(...);    self._pfl.close("grasp")
            ...
            self._pfl.dump(video_out_dir / "phase_frames.json", n_total=len(self.replay))

The helper is deliberately optional and side-effect-free if not dumped.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PhaseRange:
    label: str
    start: int
    end: int | None = None  # None until close()

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "start": self.start, "end": self.end}


@dataclass
class PhaseFrameLogger:
    """Records per-phase ``[start, end)`` ranges over a frame list (``replay``).

    ``mark``/``close`` take a snapshot of ``len(replay)`` — the same list the
    runner writes to mp4 — so the indices line up with the saved video frames.
    """

    replay: list | None = None  # the runner's frame list; if None, a counter is used
    _ranges: list[PhaseRange] = field(default_factory=list)
    _open: dict[str, PhaseRange] = field(default_factory=dict)

    def _idx(self) -> int:
        return len(self.replay) if self.replay is not None else len(self._ranges)

    def mark(self, label: str) -> None:
        """Record the start frame index for ``label``."""
        if label in self._open:
            # Re-marking an already-open phase: close it first at the same index.
            self.close(label)
        pr = PhaseRange(label=label, start=self._idx())
        self._open[label] = pr
        self._ranges.append(pr)

    def close(self, label: str) -> None:
        """Record the end frame index for ``label``."""
        pr = self._open.pop(label, None)
        if pr is None:
            return
        pr.end = self._idx()

    def ranges(self) -> list[dict[str, Any]]:
        """Return the recorded ranges as plain dicts (open phases get end=None)."""
        return [pr.to_dict() for pr in self._ranges]

    def dump(self, path: str | Path, *, n_total: int | None = None) -> Path:
        """Write ``phase_frames.json``.

        ``n_total`` is the final ``len(replay)`` (total frames written to mp4);
        stored so a reader can sanity-check coverage even if some phases never
        closed.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_total_frames": n_total if n_total is not None else self._idx(),
            "phases": self.ranges(),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
