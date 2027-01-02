# HarnessPAI task packages on Physical-RSI-Gym

HarnessPAI owns the task graph, code evolution and promotion. The task and seed are assigned by Gym. Gym already creates, resets and records the episode; do not create a simulator or start a service.

Keep `__init__.py`, `__main__.py`, `taskN.py` and `config.py` as HarnessPAI's identity and CLI scaffold. These four files are excluded from the CaP package. Gym executes `policy.py`, with the other strategy files available by explicit relative import. Call `planning.run()` once from `policy.py`. Keep phase logic and bounded retries in the strategy modules. For example:

```python
from .planning import run

result = run()
```

The CaP tools and constructors are available directly in the policy and phase modules. Use `get_observation()` for cameras and state, and follow the benchmark's frame and motion instructions. Use `import math`, explicit relative imports of strategy modules, public names, and explicit attribute or mapping access. Keep classes, simulator internals, filesystem access, and identity/CLI scaffold imports outside the strategy.

- `segment_text(camera, text)` returns `.ok` and `.segmentations`. Pass each segmentation to `mask_to_point_cloud(segmentation, camera)`. Read `.pose.position` and `.extents` from `estimate_geometry(cloud)`. Index coordinates and use Python scalar builtins for reductions.
- `get_robot_state()` provides joint, end-effector, and gripper state. Read `.ok`, `.terminated`, and `.truncated` from action results. Return phase diagnostics in `result`.
- `move_to_pose(target_pose, tolerance=0.01, max_steps=120, *, arm='primary', strategy=None)` controls arm motion only. Command the gripper separately with `open_gripper()` or `close_gripper()`.
- Return a dictionary in `result`. When a phase fails, set its top-level `termination` to a short phase-specific reason such as `grasp_failed` or `lift_failed`, and `error` to a concise observation explaining the failure. Keep per-phase measurements in `phases`. Gym independently decides task success.
