"""Benchmark-agnostic expert-trajectory providers.

An :class:`ExpertTrajectory` gives the VLM builder two things it needs:

  * a rendered expert **video** (mp4 on disk), and
 * a few sampled **keyframe** PNGs,

plus the task language and identity metadata. The builder core
(``builder.build_graph``) consumes only this interface, so any benchmark that
can produce an expert mp4 can be graphed by adding a provider here.

Two providers ship:

  * :class:`LiberoHDF5Trajectory` — reads ``data/demo_N/obs/{agentview,eye_in_hand}_rgb``
    from a LIBERO-PRO ``*_demo.hdf5``. Uses :mod:`harnesspai.envs.libero.bddl` to map
    ``(suite, task_id)`` -> bddl filename + task language.
  * :class:`VideoFileTrajectory` — any mp4 on disk + a task sentence. The
    generic fallback for non-LIBERO benchmarks (robocasa / robotwin / b1k / a
    user-recorded clip): render the mp4 however the benchmark likes, then point
    this provider at it.

Rendering is offline (imageio, no sim). Frames are evenly subsampled to keep
mp4 size within the VLM gateway's comfort zone (~40 frames).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import h5py
import imageio.v2 as imageio
import numpy as np

from harnesspai import config
from harnesspai.envs.libero import bddl as libero_bddl

# LIBERO-PRO dataset root (data/libero/datasets).
LIBERO_PRO_DATASETS = config.LIBERO_DATASETS

# hdf5 view key -> rgb obs field
_VIEW_KEY = {"agentview": "agentview_rgb", "eye_in_hand": "eye_in_hand_rgb"}


class ExpertTrajectory(Protocol):
    """Anything that can hand the builder an expert video + keyframes + text."""

    benchmark: str
    task_id: int
    task_language: str

    def render_video(
        self, out_path: Path, *, view: str = "agentview",
        max_frames: int = 40, fps: int = 10,
    ) -> Path: ...

    def sample_keyframes(self, n: int, out_dir: Path, *, view: str = "agentview") -> list[Path]: ...


# --------------------------------------------------------------------------- #
# generic mp4 provider
# --------------------------------------------------------------------------- #
@dataclass
class VideoFileTrajectory:
    """A pre-rendered expert mp4 + a task sentence. Benchmark-agnostic.

    Use this for any non-LIBERO benchmark: render the expert video however the
    benchmark's replay path does it, then wrap it here.
    """

    video_path: Path
    task_language: str
    benchmark: str = "custom"
    task_id: int = 0

    def _frames(self, *, view: str, max_frames: int) -> list[np.ndarray]:
        del view  # the mp4 already encodes whichever view was rendered
        reader = imageio.get_reader(str(self.video_path))
        total = reader.count_frames()
        if total == 0:
            raise ValueError(f"empty video {self.video_path}")
        if total > max_frames:
            idx = np.linspace(0, total - 1, max_frames).astype(int)
            frames = [reader.get_data(int(i)) for i in idx]
        else:
            frames = [reader.get_data(i) for i in range(total)]
        reader.close()
        return frames

    def render_video(
        self, out_path: Path, *, view: str = "agentview",
        max_frames: int = 40, fps: int = 10,
    ) -> Path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frames = self._frames(view=view, max_frames=max_frames)
        with imageio.get_writer(
            out_path, fps=fps, format="FFMPEG", codec="libx264",
        ) as w:
            for f in frames:
                w.append_data(np.ascontiguousarray(f))
        return out_path

    def sample_keyframes(self, n: int, out_dir: Path, *, view: str = "agentview") -> list[Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # more frames than the video so keyframes are well-spread
        frames = self._frames(view=view, max_frames=max(n, 24))
        m = len(frames)
        idx = np.linspace(0, m - 1, n).astype(int)
        paths: list[Path] = []
        for k, i in enumerate(idx):
            p = out_dir / f"keyframe_{k:02d}.png"
            imageio.imwrite(str(p), np.ascontiguousarray(frames[int(i)]))
            paths.append(p)
        return paths


# --------------------------------------------------------------------------- #
# LIBERO-PRO HDF5 provider
# --------------------------------------------------------------------------- #
@dataclass
class LiberoHDF5Trajectory:
    """Expert trajectory from a LIBERO-PRO ``*_demo.hdf5``.

    ``suite`` is a libero benchmark name (``libero_object`` / ``libero_goal`` /
    ``libero_spatial`` / ``libero_10``). ``task_id`` selects the task within it.
    The demo hdf5 is resolved from the task's bddl filename; if it is missing
    (suite not downloaded) a clear error is raised.
    """

    suite: str
    task_id: int
    benchmark: str = field(init=False)
    task_language: str = field(init=False)
    hdf5_path: Path = field(init=False)
    demo_id: int = 0

    def __post_init__(self) -> None:
        # sim-free task lookup (same order/language rule as libero.benchmark)
        self.task_language = libero_bddl.task_language(self.suite, self.task_id)
        self.benchmark = self.suite
        self.hdf5_path = libero_bddl.demo_hdf5(self.suite, self.task_id)
        if not self.hdf5_path.exists():
            raise FileNotFoundError(
                f"expert demo not found for {self.suite} task{self.task_id}: "
                f"{self.hdf5_path}. Download the suite's *_demo.hdf5 into "
                f"{LIBERO_PRO_DATASETS / self.suite}."
            )

    def _read_rgb(self, *, view: str, max_frames: int) -> np.ndarray:
        if view not in _VIEW_KEY:
            raise ValueError(f"view must be one of {list(_VIEW_KEY)}, got {view!r}")
        key = f"data/demo_{self.demo_id}/obs/{_VIEW_KEY[view]}"
        with h5py.File(str(self.hdf5_path), "r") as f:
            if key not in f:
                raise KeyError(
                    f"{self.hdf5_path} has no '{key}' (available obs: "
                    f"{list(f['data'].get(f'demo_{self.demo_id}', {}).get('obs', {}).keys())})")
            arr = f[key][:]   # (T, H, W, 3) uint8, RGB
        # MuJoCo offscreen renders are stored vertically flipped (OpenGL origin
        # is bottom-left); robosuite flips on display (np.flip(img, 0)). Do the
        # same here so the video/keyframes are upright for the VLMs.
        arr = arr[:, ::-1, :, :]
        n = arr.shape[0]
        if n == 0:
            raise ValueError(f"empty {key} in {self.hdf5_path}")
        if n > max_frames:
            idx = np.linspace(0, n - 1, max_frames).astype(int)
            arr = arr[idx]
        return arr

    def read_first_frames(
        self, n: int, *, view: str = "agentview",
    ) -> np.ndarray:
        """Read the first ``n`` raw frames of the demo (no subsampling).

        Unlike :meth:`_read_rgb` (which linspace-subsamples across the whole
        trajectory), this returns the earliest ``n`` frames verbatim — the
        opening frames where objects are still settling, so a "ready frame"
        picker can choose the one where everything has landed. The same
        vertical flip as :meth:`_read_rgb` is applied.
        Returns shape ``(k, H, W, 3)`` uint8 with ``k = min(n, total)``.
        """
        if view not in _VIEW_KEY:
            raise ValueError(f"view must be one of {list(_VIEW_KEY)}, got {view!r}")
        key = f"data/demo_{self.demo_id}/obs/{_VIEW_KEY[view]}"
        with h5py.File(str(self.hdf5_path), "r") as f:
            if key not in f:
                raise KeyError(
                    f"{self.hdf5_path} has no '{key}' (available obs: "
                    f"{list(f['data'].get(f'demo_{self.demo_id}', {}).get('obs', {}).keys())})")
            total = f[key].shape[0]
            k = min(n, max(1, total))
            arr = f[key][:k]   # (k, H, W, 3) uint8, RGB
        # MuJoCo offscreen renders are stored vertically flipped (OpenGL origin
        # is bottom-left); flip upright for the VLM (see _read_rgb).
        arr = arr[:, ::-1, :, :]
        return np.ascontiguousarray(arr)

    def render_video(
        self, out_path: Path, *, view: str = "agentview",
        max_frames: int = 40, fps: int = 10,
    ) -> Path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frames = self._read_rgb(view=view, max_frames=max_frames)
        with imageio.get_writer(
            out_path, fps=fps, format="FFMPEG", codec="libx264",
        ) as w:
            for f in frames:
                w.append_data(np.ascontiguousarray(f))
        return out_path

    def sample_keyframes(self, n: int, out_dir: Path, *, view: str = "agentview") -> list[Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        frames = self._read_rgb(view=view, max_frames=max(n, 24))
        m = len(frames)
        idx = np.linspace(0, m - 1, n).astype(int)
        paths: list[Path] = []
        for k, i in enumerate(idx):
            p = out_dir / f"keyframe_{k:02d}.png"
            imageio.imwrite(str(p), np.ascontiguousarray(frames[int(i)]))
            paths.append(p)
        return paths
