"""Single CLI for the capability step: ``run`` / ``classify`` / ``rollout`` /
``aggregate`` / ``perturb`` / ``phase``.

    python -m harnesspai.evolution.stages.capability.cli run --benchmark libero_goal
    python -m harnesspai.evolution.stages.capability.cli classify
    python -m harnesspai.evolution.stages.capability.cli rollout --task-id 8 --episode 50
    python -m harnesspai.evolution.stages.capability.cli aggregate --results-dir logs/capability \
        --out-dir runs/libero/libero_10/1_capability
    python -m harnesspai.evolution.stages.capability.cli perturb --benchmark libero_10
    python -m harnesspai.evolution.stages.capability.cli phase --eval-dir runs/libero/libero_object/1_capability

Each subcommand delegates to the module that owns it; ``--help`` on a subcommand
forwards to that module's own argparse.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]

    if cmd == "run":  # classify -> rollout -> aggregate, skipping finished stages
        from harnesspai.evolution.stages.capability.harness import main as m
        return m(rest)
    if cmd == "classify":
        from harnesspai.evolution.stages.capability.node_policy import main as m
        return m(rest)
    if cmd == "rollout":
        from harnesspai.evolution.stages.capability.eval_rollout import main as m
        return m(rest)
    if cmd == "aggregate":
        from harnesspai.evolution.stages.capability.aggregate import main as m
        return m(rest)
    if cmd == "perturb":
        from harnesspai.evolution.stages.capability.perturb import main as m
        return m(rest)
    if cmd == "phase":
        from harnesspai.evolution.stages.capability.phase.harness import main as m
        return m(rest)

    print(f"unknown subcommand {cmd!r}; "
          f"expected run|classify|rollout|aggregate|perturb|phase")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
