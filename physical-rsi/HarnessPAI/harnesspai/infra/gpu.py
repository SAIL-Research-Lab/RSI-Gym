"""GPU selection for the service scripts: query every GPU, pick by free memory.

``nvidia-smi`` only reports physical indices; inside a container or under
``CUDA_VISIBLE_DEVICES`` the numbers a process may use are different, so the
physical index is mapped back through ``CUDA_VISIBLE_DEVICES`` when it is set.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class GPU:
    index: int                 # index as seen by a process in this shell
    physical: int              # nvidia-smi index
    name: str
    used_mib: int
    total_mib: int
    util: int

    @property
    def free_mib(self) -> int:
        return self.total_mib - self.used_mib

    def __str__(self) -> str:
        return (f"gpu{self.index} ({self.name}, {self.free_mib}/{self.total_mib} MiB free, "
                f"{self.util}% util)")


def query() -> list[GPU]:
    """Every visible GPU, sorted by physical index."""
    if shutil.which("nvidia-smi") is None:
        raise SystemExit("nvidia-smi not found: no GPU host?")
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    gpus = []
    for line in out.strip().splitlines():
        idx, name, used, total, util = (x.strip() for x in line.split(","))
        gpus.append(GPU(int(idx), int(idx), name, int(used), int(total), int(util)))

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in (None, "", "all", "-1"):
        # "1,3" or "GPU-<uuid>" — map logical -> physical where we can.
        mapping: list[int] = []
        for token in (t.strip() for t in visible.split(",")):
            mapping.append(int(token) if token.isdigit() else -1)
        by_physical = {g.physical: g for g in gpus}
        remapped = []
        for logical, physical in enumerate(mapping):
            g = by_physical.get(physical)
            if g is not None:
                remapped.append(GPU(logical, g.physical, g.name, g.used_mib, g.total_mib, g.util))
        if remapped:
            gpus = remapped
    return gpus


def pick(
    count: int = 1,
    *,
    min_free_mib: int = 0,
    exclude: set[int] | None = None,
    allow_fewer: bool = True,
) -> list[GPU]:
    """The ``count`` idlest GPUs (most free memory, then lowest utilization).

    With ``allow_fewer`` (default) a host that exposes fewer GPUs than requested
    gets all of them and a warning; ``allow_fewer=False`` makes that an error."""
    exclude = exclude or set()
    candidates = [g for g in query() if g.index not in exclude and g.free_mib >= min_free_mib]
    candidates.sort(key=lambda g: (-g.free_mib, g.util, g.index))
    if len(candidates) < count:
        listed = ", ".join(f"gpu{g.index}={g.free_mib}MiB" for g in query()) or "(none)"
        if not candidates or not allow_fewer:
            raise SystemExit(
                f"need {count} GPU(s) with >= {min_free_mib} MiB free, found {len(candidates)}. "
                f"Visible: {listed}"
            )
        print(f"[gpu] WARNING: requested {count} GPUs, only {len(candidates)} usable "
              f"({listed}); using them", file=sys.stderr)
    return candidates[:count]


def as_cli() -> None:
    """``python -m harnesspai.infra.gpu [--count N] [--min-free MiB] [--csv]``."""
    import argparse

    ap = argparse.ArgumentParser(description="list visible GPUs / pick the idlest ones")
    ap.add_argument("--count", type=int, default=0, help="pick N GPUs (default: list all)")
    ap.add_argument("--min-free", type=int, default=0, help="require this much free memory (MiB)")
    ap.add_argument("--csv", action="store_true", help="comma-separated indices, for shell use")
    ap.add_argument("--strict", action="store_true", help="fail if fewer GPUs are visible")
    args = ap.parse_args()

    if args.count:
        gpus = pick(args.count, min_free_mib=args.min_free, allow_fewer=not args.strict)
        print(",".join(str(g.index) for g in gpus) if args.csv
              else "\n".join(str(g) for g in gpus))
    else:
        for g in query():
            print(g)


if __name__ == "__main__":
    as_cli()
