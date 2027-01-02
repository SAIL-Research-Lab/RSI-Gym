"""``harnesspai`` command line.

    harnesspai env list|check|setup [KEY ...]
    harnesspai serve up|down|status SERVICE ... [--gpus 0,2]

    harnesspai graph    ...   optional step 1: expert video -> workflow graph
    harnesspai expert   ...   optional step 1: graph-guided expert understanding
    harnesspai assess   ...   optional step 2: VLA/WAM capability (run|classify|rollout|aggregate|perturb|phase)
    harnesspai perceive ...   optional step 3: perception-module evolution
    harnesspai evolve   ...   main closed loop

Stage subcommands forward their arguments to the stage's own CLI (``--help``).
``harnesspai --lang en|zh <cmd> ...`` picks the language of terminal output and reports.
"""

from __future__ import annotations

import argparse
import os
import sys

from harnesspai import config
from harnesspai.infra import mamba, services


def _gpus(text: str) -> list[int]:
    return [int(g) for g in text.split(",") if g.strip()]


def _cmd_env(args: argparse.Namespace) -> int:
    keys = args.keys or config.env_keys()
    if args.action == "list":
        for k in keys:
            s = config.env_spec(k)
            state = "ok" if s.python.exists() else "missing"
            print(f"{k:10s} {s.name:16s} spec={s.spec or '-':16s} {state}")
        return 0
    if args.action == "check":
        failed = 0
        for k in keys:
            ok, msg = mamba.check(k)
            failed += not ok
            print(f"[{'PASS' if ok else 'FAIL'}] {k} ({config.env_spec(k).name})")
            print("    " + msg.replace("\n", "\n    "))
        return 1 if failed else 0
    rc = 0
    for k in keys:
        rc |= mamba.setup(k)
    return rc


def _cmd_serve(args: argparse.Namespace) -> int:
    names = args.services or services.names()
    rc = 0
    for name in names:
        for gpu in _gpus(args.gpus):
            if args.action == "up":
                print(services.up(name, gpu))
                if args.wait:
                    ok = services.wait(name, gpu)
                    print(f"  {'READY' if ok else 'TIMEOUT'} {services.endpoint(name, gpu)}")
                    rc |= not ok
            elif args.action == "down":
                print(services.down(name, gpu))
            else:
                ok = services.healthy(name, gpu)
                print(f"{name:16s} gpu{gpu} {services.endpoint(name, gpu):28s} "
                      f"{'up' if ok else 'down'}")
    return rc


# stage subcommand -> "module:function" (function takes argv or reads sys.argv)
STAGES = {
    "graph": "harnesspai.evolution.stages.graph.__main__:main",
    "expert": "harnesspai.evolution.stages.graph.expert.__main__:main",
    "assess": "harnesspai.evolution.stages.capability.cli:main",
    "perceive": "harnesspai.evolution.stages.perception.harness:main",
    "evolve": "harnesspai.evolution.loop:main",
}


def _run_stage(name: str, argv: list[str]) -> int:
    import importlib
    import inspect

    module, func = STAGES[name].split(":")
    fn = getattr(importlib.import_module(module), func)
    if inspect.signature(fn).parameters:
        return fn(argv) or 0
    sys.argv = [f"harnesspai {name}", *argv]
    return fn() or 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="harnesspai")
    ap.add_argument("--lang", choices=["zh", "en"],
                    help="language of terminal output and reports (default: HARNESSPAI_LANG, "
                         "configs/local.yaml lang, or zh); must come first")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("env", help="micromamba environments")
    e.add_argument("action", choices=["list", "check", "setup"])
    e.add_argument("keys", nargs="*", help="env keys from configs/envs.yaml (default: all)")
    e.set_defaults(func=_cmd_env)

    s = sub.add_parser("serve", help="model services")
    s.add_argument("action", choices=["up", "down", "status"])
    s.add_argument("services", nargs="*", help="service names (default: all)")
    s.add_argument("--gpus", default="0")
    s.add_argument("--wait", action="store_true", help="block until healthy")
    s.set_defaults(func=_cmd_serve)
    return ap


def _take_lang(argv: list[str]) -> list[str]:
    """Strip a leading ``--lang zh|en`` and export it as HARNESSPAI_LANG."""
    if len(argv) >= 2 and argv[0] == "--lang":
        os.environ["HARNESSPAI_LANG"] = argv[1]
        return argv[2:]
    if argv and argv[0].startswith("--lang="):
        os.environ["HARNESSPAI_LANG"] = argv[0].split("=", 1)[1]
        return argv[1:]
    return argv


def main(argv: list[str] | None = None) -> int:
    argv = _take_lang(list(sys.argv[1:] if argv is None else argv))
    if argv and argv[0] in STAGES:
        return _run_stage(argv[0], argv[1:])
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
