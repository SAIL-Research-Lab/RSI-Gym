"""Run source training, target adaptation and transfer evaluation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

import yaml

from services.common.config import load_config

ROOT = Path(__file__).resolve().parent
LIBERO_GROUPS = {
    # LIBERO-Pro Overall-level v2 targets follow L1, L2, L3 order.
    "1": ("01-overall-v2-object", [
        "libero_object_swap/pick_up_the_alphabet_soup_and_place_it_in_the_basket",
    ], [
        "libero_object_swap/pick_up_the_milk_and_place_it_in_the_basket",
        "libero_10_swap/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
        "libero_goal_swap/put_the_cream_cheese_in_the_bowl",
    ]),
    "2": ("02-overall-v2-goal", [
        "libero_goal_swap/open_the_middle_drawer_of_the_cabinet",
    ], [
        "libero_goal_swap/open_the_top_drawer_and_put_the_bowl_inside",
        "libero_spatial_swap/pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
        "libero_10_swap/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
    ]),
}

# Optional task pairs, independent of the default transfer groups.
LIBERO_PAIRS = {
    "01-spatial": (
        "libero_spatial_swap/pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
        "libero_spatial_swap/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    ),
    "02-goal": (
        "libero_goal_swap/open_the_top_drawer_and_put_the_bowl_inside",
        "libero_goal_swap/put_the_bowl_on_top_of_the_cabinet",
    ),
    "03-long": (
        "libero_goal_swap/turn_on_the_stove",
        "libero_10_swap/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
    ),
    "04-object": (
        "libero_object_swap/pick_up_the_butter_and_place_it_in_the_basket",
        "libero_object_swap/pick_up_the_ketchup_and_place_it_in_the_basket",
    ),
}

ROBODOJO_GROUPS = {
    # Each target list follows L1 (near), L2 (medium), L3 (far) transfer order.
    "1": ("01-stack_blocks", [
        "generalization/stack_blocks",
    ], [
        "generalization/stack_bowls",
        "precision/build_tower",
        "long_horizon/play_stacking_toy",
    ]),
    "2": ("02-imitate_sorting_sequence", [
        "memory/imitate_sorting_sequence",
    ], [
        "memory/cover_blocks",
        "memory/press_by_number",
        "long_horizon/classify_objects",
    ]),
    "3": ("03-fasten_screws", [
        "precision/fasten_screws",
    ], [
        "precision/deposit_coin",
        "precision/insert_key",
        "long_horizon/put_bottles_into_dustbin",
    ]),
}
BENCHMARK_GROUPS = {"libero-pro": LIBERO_GROUPS, "robodojo": ROBODOJO_GROUPS}
METHODS = ("aspire", "rpent", "harnesspai", "embodiedevo", "esi", "zetta", "reweave")
METHOD_FROZEN = {"aspire": ["harness.skills"], "rpent": ["harness.memory"]}


class StageFailed(ValueError):
    """A transfer stage ran without producing a usable result."""


def launch(config, config_path, args, deployment, *, workspace=None, resume=False):
    """Launch training or evaluation using the existing entry points."""
    output = Path(config["output_dir"])
    backend = args.execution or config.get("sandbox", {}).get("backend", "local")
    python = (deployment.get("sandbox", {}).get("runner_python", sys.executable)
              if backend == "harbor" else sys.executable)
    command = [python, "-u", "-m", "evaluation" if workspace is not None else "main"]
    command += ["--config", str(config_path), "--services-config", str(args.services_config),
                "--resume-dir" if resume else "--output-dir", str(output)]
    if args.execution:
        command += ["--execution", args.execution]
    if workspace is not None:
        command += ["--workspace", str(workspace)]
    elif args.no_panel:
        command += ["--no-panel"]
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    subprocess.run(command, cwd=ROOT, check=True)


def read_stage_result(output):
    path = output / "result.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def stage_completed(result):
    for entry in result.get("evaluations", []):
        if entry.get("expected_trials") is not None and (
                entry.get("state") != "succeeded" or
                entry.get("evaluated_trials") != entry["expected_trials"]):
            return False
    return result.get("state") == "completed" and any(
        entry.get("state") != "incomplete" and entry.get("metrics", entry).get("evaluated_trials", 0) > 0
        for entry in result.get("evaluations", []))


def require_completed_stage(output):
    if not stage_completed(read_stage_result(output)):
        raise StageFailed(f"stage has no usable result: {output}")


def inherit_checkpoint(config, record, backend, *, dry_run):
    """Set the starting checkpoint from the final training round in a saved record."""
    if dry_run and not record.is_file():
        print(f"Checkpoint will be read from {record}", flush=True)
        return
    rounds = json.loads(record.read_text(encoding="utf-8"))
    if not rounds or not rounds[-1].get("checkpoint"):
        raise ValueError(f"No trained checkpoint in {record}")
    checkpoint = Path(rounds[-1]["checkpoint"]).expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint from {record} is missing: {checkpoint}")
    config.setdefault("train", {}).setdefault(backend, {})["checkpoint"] = str(checkpoint)


def run_stage(template, tasks, output, config_path, args, deployment, *, parent=None, workspace=None):
    """Skip completed stages and resume interrupted training in place."""
    resume = False
    if output.exists():
        resume = not stage_completed(read_stage_result(output))
        if not resume:
            print(f"skipping existing stage: {output}", flush=True)
            return
        if not (output / "experiment.json").is_file():
            raise ValueError(f"resume requires experiment.json in {output}")
        if not (output / "workspace").is_dir():
            raise ValueError(f"resume requires workspace/ in {output}")
        print(f"resuming stage: {output}", flush=True)
    if resume and config_path.is_file():
        config = load_config(config_path)
        config["output_dir"] = str(output)
    else:
        config = deepcopy(template)
        config.pop("inherit_from", None)
        config["output_dir"] = str(output)
        config["tasks"]["names"] = tasks
        if config["method"]["name"] == "harnesspai":
            task, = tasks
            graph = ROOT / "adapters/harnesspai/graphs" / config["tasks"]["benchmark"] / f"{task}.json"
            if not graph.is_file():
                raise ValueError(f"HarnessPAI graph missing: {graph}")
            config["method"].update(graph=str(graph.relative_to(ROOT)), suite=task.rsplit("/", 1)[0])
        if parent is not None:
            config["inherit_from"] = str(parent)
        upstream = workspace.parent if workspace is not None else parent
        if config["method"]["name"] == "esi" and upstream is not None:
            benchmark = config["tasks"]["benchmark"]
            runtime = load_config(ROOT / "configs" / "benchmarks" / f"{benchmark}.yaml")["vla"]["runtime"]
            backend = "rlinf_torch" if runtime == "rlinf" else runtime
            inherit_checkpoint(config, upstream / "esi-rounds.json", backend, dry_run=args.dry_run)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"\n{output}: {tasks}", flush=True)
    try:
        launch(config, config_path, args, deployment, workspace=workspace, resume=resume)
    except subprocess.CalledProcessError as exc:
        if (exc.returncode in (-signal.SIGINT, 128 + signal.SIGINT)
                or read_stage_result(output).get("state") == "cancelled"):
            raise KeyboardInterrupt from exc
        raise StageFailed(f"stage process exited with code {exc.returncode}: {output}") from exc
    if not args.dry_run:
        require_completed_stage(output)


def run_group(group, template, output, args, deployment):
    """Train one source, then independently adapt and back-evaluate each target."""
    name, source_tasks, target_tasks = group
    root, configs = output / name, output / "configs" / name
    source_output = root / "source"
    stages = []

    def attempt(stage, tasks, **options):
        destination = root / stage
        try:
            run_stage(template, tasks, destination, (configs / stage).with_suffix(".yaml"),
                      args, deployment, **options)
        except StageFailed as exc:
            stages.append((destination, "failed", str(exc)))
            return False
        stages.append((destination, "completed", ""))
        return True

    if args.stage in ("all", "both", "source"):
        run_stage(template, source_tasks, source_output, configs / "source.yaml", args, deployment)
        stages.append((source_output, "completed", ""))
    if args.stage == "source":
        return stages
    parent = source_output if args.stage in ("all", "both") else args.inherit_from
    if parent is not None and not args.dry_run:
        if args.inherit_from is not None:
            require_completed_stage(parent)
        if not (parent / "workspace").is_dir():
            raise ValueError(f"source workspace is missing: {parent}")
    for task in target_tasks:
        if args.stage in ("all", "both", "target"):
            target = Path("target") / task
            back = Path("back_evaluation") / task
            if attempt(target, [task], parent=parent):
                attempt(back, source_tasks, workspace=root / target / "workspace")
            else:
                stages.append((root / back, "skipped", "target training failed"))
        if args.stage in ("all", "no_transfer_target"):
            attempt(Path("no_transfer_target") / task, [task])
    return stages


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS,
                        help="Select configs/<method>.yaml; defaults to ASPIRE or the method in --config")
    parser.add_argument("--config", type=Path,
                        help="Custom base YAML; relative paths are resolved from the repository root")
    parser.add_argument("--services-config", type=Path, default=Path("configs/services.yaml"))
    parser.add_argument("--benchmark", choices=tuple(BENCHMARK_GROUPS),
                        help="Benchmark to transfer; defaults to the benchmark in --config")
    parser.add_argument("--group", default="1",
                        help="Built-in group number for the selected benchmark; all: all its groups")
    parser.add_argument("--parallel", type=int, default=1,
                        help="Maximum concurrent groups; stages stay sequential within each group")
    parser.add_argument("--stage", choices=("all", "both", "source", "target", "no_transfer_target"), default="all",
                        help="all: source, independent targets with back evaluation, and fresh target baselines; "
                             "both: source and targets with back evaluation; no_transfer_target: fresh targets only; "
                             "target: optionally use --inherit-from, then back-evaluate each target")
    parser.add_argument("--inherit-from", type=Path,
                        help="Existing source experiment, only with --stage target and a single group")
    parser.add_argument("--output-dir", type=Path,
                        help="Campaign directory, defaults to output_dir in the method configuration. "
                             "Completed stages are skipped and interrupted training stages are resumed.")
    parser.add_argument("--execution", choices=("local", "harbor"))
    parser.add_argument("--freeze", action="store_true",
                        help="Freeze ASPIRE's shared skills or RPent's memory for this run")
    parser.add_argument("--no-panel", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Save stage YAML files and print commands without launching experiments")
    args = parser.parse_args(argv)
    if args.parallel < 1:
        parser.error("--parallel must be at least 1")
    if args.parallel > 1:
        args.no_panel = True
    if args.inherit_from and (args.stage != "target" or args.group == "all"):
        parser.error("--inherit-from requires --stage target and one group")
    args.config = (ROOT / (args.config or f"configs/{args.method or 'aspire'}.yaml")).resolve()
    args.services_config = (ROOT / args.services_config).resolve()
    if args.inherit_from:
        args.inherit_from = (ROOT / args.inherit_from).resolve()
    try:
        template = load_config(args.config)
        deployment = load_config(args.services_config)
        method = template.get("method", {})
        if (method.get("name") not in METHODS or method.get("evaluation")
                or method.get("mode") == "evaluate"):
            raise ValueError(f"base configuration must select a learning method from {', '.join(METHODS)}")
        if args.method and method["name"] != args.method:
            raise ValueError("--method must match the method in --config")
        if args.freeze:
            frozen = METHOD_FROZEN.get(method["name"])
            if frozen is None:
                raise ValueError(f"--freeze is not supported for {method['name']}")
            template.setdefault("training", {})["frozen_components"] = frozen
        benchmark = args.benchmark or template.get("tasks", {}).get("benchmark", "libero-pro")
        if benchmark not in BENCHMARK_GROUPS:
            raise ValueError(f"no transfer groups for benchmark {benchmark}")
        template["tasks"] = {**template.get("tasks", {}), "benchmark": benchmark}
        available_groups = BENCHMARK_GROUPS[benchmark]
        if args.group != "all" and args.group not in available_groups:
            raise ValueError(f"unknown group {args.group}; choose from {list(available_groups)} or all")
        campaign = "libero" if benchmark == "libero-pro" else benchmark
        output = (ROOT / (args.output_dir or template.get("output_dir")
                          or f"runs/{campaign}-transfer-{method['name']}")).resolve()
        print(f"Campaign: {output}", flush=True)
        groups = tuple(available_groups) if args.group == "all" else (args.group,)
        if args.parallel == 1:
            group_results = [run_group(available_groups[number], template, output, args, deployment) for number in groups]
        else:
            with ThreadPoolExecutor(max_workers=args.parallel) as pool:
                futures = [pool.submit(run_group, available_groups[number], template, output, args, deployment)
                           for number in groups]
                group_results = [future.result() for future in futures]
        if args.dry_run:
            return 0
        stages = [stage for group_result in group_results for stage in group_result]
        counts = Counter(state for _, state, _ in stages)
        summary = "completed"
        if counts["failed"]:
            summary = "partially completed" if counts["completed"] else "failed"
        print(f"\nTransfer {summary} ({counts['completed']} completed, {counts['failed']} failed, {counts['skipped']} skipped)")
        for path, state, reason in stages:
            print(f"  {state}: {path.relative_to(output)}" + (f" ({reason})" if reason else ""))
        return int(bool(counts["failed"]))
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"transfer stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    # run.bash selects the runner environment; services.bash owns shared services.
    if not any(option in sys.argv[1:] for option in ("--dry-run", "--help", "-h")):
        os.execvp("bash", ["bash", str(ROOT / "run.bash"), "--transfer", *sys.argv[1:]])
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
