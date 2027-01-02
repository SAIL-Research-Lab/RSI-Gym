"""Benchmark registry for the perception stage (optional step 3).

Each bench reads the capability stage's per-episode rollout mp4s
(``runs/<bench>/<suite>/1_capability/base_test``) and the matching
``memory/task/data/<suite>/task_prompts.json`` of ``original`` instructions.

LIBERO-PRO perturbation suites (swap/task) live under the same base-suite dir but
in a ``swap_test``/``task_test`` subdir with the SAME nested rollout layout
(``task{N}/ep{ep}/{success|failure}.mp4``) and PERTURBED instructions
(``task_perturbed`` field). A ``variant`` field selects base/swap/task.

Add a new benchmark by appending a ``BenchSpec`` to ``BENCHES``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from harnesspai import config, layout


@dataclass(frozen=True)
class BenchSpec:
    name: str            # CLI / display key, e.g. "libero_10"
    suite: str           # base suite, e.g. "libero_10" (runs/<bench>/<suite>/)
    task_library: str    # under memory/task/data/<bench>/, e.g. "libero_10"
    variant: str = "base"  # base | swap | task (LIBERO-PRO perturbation)

    @property
    def harness_dir(self) -> Path:
        """``runs/<bench>/<suite>`` — root of every stage's artifacts for this suite."""
        return layout.suite_dir(self.suite)

    @property
    def _eval_dir(self) -> Path:
        cap = layout.stage_dir(self.suite, "capability")
        return cap if self.variant == "base" else cap / f"{self.variant}_test"

    @property
    def rollouts_dir(self) -> Path:
        """Return the rollout root for either the legacy or migrated layout."""
        if self.variant == "base":
            candidates = (
                self._eval_dir / "base_test",
                self._eval_dir / "rollout_logs",
            )
        else:
            candidates = (
                self._eval_dir,
                self._eval_dir / "rollout_logs",
            )
        for candidate in candidates:
            if not candidate.is_dir():
                continue
            if (
                any(candidate.glob("task*_ep*.mp4"))
                or any(candidate.glob("task*_ep*/*.mp4"))
                or any(candidate.glob("task*/ep*/*.mp4"))
            ):
                return candidate
        return candidates[0]

    @property
    def out_dir(self) -> Path:
        # perception output goes to 2_perception/{swap,task} for variants so they
        # don't clobber the base run.
        base = layout.stage_dir(self.suite, "perception")
        return base if self.variant == "base" else base / self.variant

    @property
    def task_prompts_json(self) -> Path:
        return config.TASK_MEMORY_DIR / layout.bench_of(self.suite) / self.task_library / "task_prompts.json"

    @property
    def instruction_field(self) -> str:
        """Which task_prompts.json field holds this variant's instruction."""
        return "task_perturbed" if self.variant == "task" else "original"

    @property
    def scene_label_dir(self) -> Path:
        """scene_label dir with per-task labeled.png (gold-standard annotated frame).

        Only base suites have this; swap/task reuse the base suite's labeled image.
        """
        return layout.stage_dir(self.suite, "scene_label")

    @property
    def expert_dir(self) -> Path:
        """0_expert dir with per-task .md (noun->appearance description)."""
        return layout.stage_dir(self.suite, "expert")

    def expert_path(self, task_id: int) -> Path:
        return self.expert_dir / f"task{task_id}.md"

    def variant_specs(self) -> list["BenchSpec"]:
        """The base/swap/task trio for this bench's suite.

        Always returns the three variants (base, swap, task) regardless of which
        variant this spec is, so a joint run can load eps from all three. swap/task
        dirs that don't exist on disk are skipped at rollout-load time.
        """
        base = BenchSpec(self.suite, self.suite, self.task_library, "base")
        swap = BenchSpec(self.suite + "_swap", self.suite, self.task_library, "swap")
        task = BenchSpec(self.suite + "_task", self.suite, self.task_library, "task")
        return [base, swap, task]


BENCHES: dict[str, BenchSpec] = {
    f"{suite}{suffix}": BenchSpec(f"{suite}{suffix}", suite, suite, variant)
    for suite in ("libero_10", "libero_goal", "libero_object", "libero_spatial")
    for suffix, variant in (("", "base"), ("_swap", "swap"), ("_task", "task"))
}


def get_bench(name: str) -> BenchSpec:
    key = name.strip().lower()
    if key not in BENCHES:
        raise KeyError(f"unknown bench {name!r}; known: {sorted(BENCHES)}")
    return BENCHES[key]
