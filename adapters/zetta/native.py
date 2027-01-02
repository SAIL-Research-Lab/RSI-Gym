"""Launch unmodified Zetta campaigns and rollouts in Gym-owned contexts."""
import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
import sys
from threading import Event, Thread
import time

from adapters.asp.run import close_robot_job
from adapters.runtime.runners.base import native_model_binding
from clients.robot import RobotClient
from clients.tasks import task_identity
from evaluation import call_evaluation
from services.common.artifacts import write_json
from services.common.processes import terminate_process
from services.common.telemetry import HEADER, child_context, current_context


def execution_arguments(task):
    return {**task_identity(task), "executor": "asp", "init_mode": "saved",
            "control_mode": "ee_delta", "camera_width": 256, "camera_height": 256,
            "benchmark_options": {"include_scene_state": True, "settle_steps": 15,
                                  "settle_gripper_mode": "open", "exclude_settle_from_horizon": True}}


def bundle_evaluation_request(task, bundle, workspace):
    shutil.copyfile(bundle, Path(workspace) / "bundle.json")
    return {**execution_arguments(task), "policy_options": {"task": task}}


def upstream_environment(config):
    repository = Path(__file__).resolve().parents[2]
    source = (repository / Path(config["method"]["source_root"]).expanduser()).resolve()
    paths = [str(source), str(repository), str(repository / "physical-rsi/RPent")]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join((*paths, os.environ.get("PYTHONPATH", "")))
    return source


def invoke(script, arguments):
    previous = sys.argv
    try:
        sys.argv = [str(script), *map(str, arguments)]
        runpy.run_path(str(script), run_name="__main__")
        return 0
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            return exc.code or 0
        raise RuntimeError(str(exc.code)) from exc
    finally:
        sys.argv = previous


def llm_planner(config):
    return "claude_code" if config["llm"].get("protocol") == "anthropic" else "codex"


def configure_llm(config, url, token, *, context=None):
    # Both the offline planner and online Role1 use the same metered Gym route.
    os.environ.pop("ZETTA_API_PROVIDERS", None)
    os.environ.update(ZETTA_ROLE1_BASE_URL=f"{url}/v1", ZETTA_RUNTIME_TOKEN=token)
    if llm_planner(config) == "claude_code":
        binding = native_model_binding(config["llm"])
        context = current_context() if context is None else dict(context)
        context.pop("request_id", None)
        os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
        os.environ.update(ANTHROPIC_BASE_URL=binding["base_url"], ANTHROPIC_API_KEY="physical-rsi-gateway",
                          ANTHROPIC_CUSTOM_HEADERS=f"{HEADER}: {json.dumps(context)}",
                          CLAUDE_CODE_DISABLE_AUTO_MEMORY="1", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
    else:
        os.environ.update(CODEX_BASE_URL=f"{url}/v1", CODEX_API_KEY=token)


def role1_arguments(config):
    return ["--role1-planner", llm_planner(config), "--role1-model", config["llm"]["model"],
            "--role1-timeout-s", "180", "--role1-require-visual-review", "--max-recovery-actor-calls", "4"]


@contextmanager
def stop_with_parent():
    """The native queue detaches rollout processes from its own process group."""
    parent = os.getppid()
    done = Event()

    def watch():
        while not done.wait(.2):
            if os.getppid() != parent:
                os.kill(os.getpid(), signal.SIGTERM)
                return

    thread = Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def rollout(config, source, task, arguments, robot_job=None):
    from rpent.robots.components.pi05_vla_client import Pi05VLAClient
    from clients.pi05 import ActionRPC
    from rpent.utils.rpc import make_rpc_client
    from .compat.runtime import Runtime, serve

    selected = argparse.ArgumentParser(add_help=False)
    selected.add_argument("--seed", required=True, type=int)
    selected.add_argument("--logical-id", required=True)
    selected.add_argument("--attempt-index", required=True)
    selected.add_argument("--result-file", required=True, type=Path)
    run, _ = selected.parse_known_args(arguments)
    robot = RobotClient(config["services"]["robot"])
    pending_result = None
    if robot_job:
        control = robot.bind_control(robot_job)
    else:
        # The queue treats a published result as final, including during recovery.
        pending_result = run.result_file.with_name(f"{run.result_file.name}.pending")
        arguments = [*arguments, "--result-file", str(pending_result)]
        control = robot.start_control({**execution_arguments(task), "seed": run.seed},
                                    request_id=f"zetta:{run.logical_id}:{run.attempt_index}")
    succeeded = False
    try:
        provider = config["provider"]["pi05_libero_rlinf"]
        with closing(make_rpc_client(provider["url"])) as connection:
            policy = Pi05VLAClient(ActionRPC(connection), embodiment="libero")
            runtime = Runtime(
                control, policy.predict, task, run.seed, config["method"]["vla_checkpoint"],
                allow_missing_critic_features=bool(
                    config.get("inherit_from") or config["method"].get("allow_missing_critic_features")
                ),
            )
            context = child_context(current_context(), job_id=control.job["job_id"])
            with serve(runtime, config["llm"]["base_url"], context=context) as (url, token):
                configure_llm(config, url, token, context=context)
                code = invoke(source / "robots/libero/run_evolution_rollout.py", [*arguments, "--runtime-url", url])
        succeeded = code == 0
    finally:
        if pending_result is not None and not succeeded:
            robot.request(f"/v1/jobs/{control.job['job_id']}/cancel", {})
    if pending_result is not None:
        if succeeded:
            record = close_robot_job(robot, control)
            if record["status"] != "succeeded":
                raise RuntimeError(f"robot job ended as {record['status']}: {record.get('error', '')}")
        if pending_result.is_file():
            pending_result.replace(run.result_file)
    return code


def evaluate(request, config, source):
    from zetta.evolution.jsonio import canonical_sha256, read_json
    from zetta.evolution.schedule import policy_rng_seed

    task, seed = request["task"], request["seed"]
    bundle_path = Path(request["workspace"]) / "bundle.json"
    bundle = read_json(bundle_path)
    output = Path(request["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    policy_rng = policy_rng_seed(master_seed=config["method"].get("master_seed", 0),
                                 task=f"{task['suite']}/{task['task_name']}", environment_seed=seed)
    return rollout(config, source, task, [
        "--suite", task["suite"], "--task-id", str(task["task_id"]),
        "--task", f"{task['suite']}/{task['task_name']}", "--expected-task-language", task["instruction"],
        "--seed", str(seed), "--policy-rng", str(policy_rng),
        "--logical-id", current_context()["attempt_id"], "--attempt-index", "0",
        "--generation", str(bundle["generation"]), "--bundle", str(bundle_path),
        "--bundle-sha256", canonical_sha256(bundle), "--baseline-mode", "active_bundle",
        "--output-dir", str(output), "--result-file", request["result_path"],
        *role1_arguments(config),
    ], request["robot_job"])


def campaign(request, config, source, request_path):
    from zetta.evolution.jsonio import atomic_write_json, canonical_sha256, file_sha256, read_json
    from zetta.evolution.models import CampaignManifest
    from zetta.evolution.schedule import policy_rng_seed
    from zetta.evolution.store import CampaignStore

    task = request["task"]
    name = f"{task['suite']}/{task['task_name']}"
    seeds = config["tasks"]["seeds"]
    training, validation = seeds["train"], seeds["validation"]
    root = Path(request["root"])
    queue = root / "queue"
    if request.get("resume"):
        from zetta.evolution.queue import SharedHostQueue

        store = CampaignStore(root)
        if store.manifest().task != name:
            raise ValueError("Zetta resume task does not match the saved campaign")
        if store.state()["phase"] == "complete":
            write_json(request["result_path"], store.status())
            return 0
        # Previous local execution and robot jobs have been cleaned up.
        SharedHostQueue(queue).recover_abandoned("gym", stale_after_s=0)
        return run_campaign(request, config, source, store, queue)

    schedule = root.parent / "schedule.json"
    write_json(schedule, {
        "task": name, "rollout_seeds": training, "heldout_seeds": validation,
        "policy_rng_by_seed": {
            str(seed): policy_rng_seed(master_seed=config["method"].get("master_seed", 0),
                                       task=name, environment_seed=seed) for seed in (*training, *validation)
        },
    })
    arguments = [
        "--output-root", root, "--campaign-id", current_context()["attempt_id"],
        "--repository-root", source, "--runtime-python", sys.executable, "--code-commit", request["revision"],
        "--suite", task["suite"], "--task-id", task["task_id"], "--task", name,
        "--task-language", task["instruction"], "--schedule-from-manifest", schedule,
        "--rollout-count", len(training), "--heldout-count", len(validation),
        "--fixed-heldout-seeds", ",".join(map(str, validation)),
        "--initial-logical-slots", 1, "--maximum-logical-slots", 1, "--continuous-logical-slots", 1,
        "--maximum-api-concurrency", 1, "--heldout-mode", "validation",
        "--same-seed-max-rounds", 20, "--heldout-max-rounds", 20,
        "--runtime-url", "http://127.0.0.1:0", "--agent-model", config["llm"]["model"],
        *role1_arguments(config),
    ]
    if parent := config.get("inherit_from"):
        bundle = Path(parent) / "workspace" / "bundle.json"
        arguments += ["--parent-bundle", bundle, "--generation", read_json(bundle)["generation"] + 1]
    code = invoke(source / "scripts/evolution/prepare_libero_campaign.py", arguments)
    if code:
        return code

    # Freeze the Gym launch command before the native store takes ownership.
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["runtime"]["heldout_gate_kind"] = "heldout_fixed"
    manifest["runtime"]["stage_planner"] = llm_planner(config)
    for key in ("rollout_command", "same_seed_gate_rollout_command"):
        argv = manifest["runtime"][key][2:]
        position = argv.index("--runtime-url")
        del argv[position:position + 2]
        manifest["runtime"][key] = [
            sys.executable, "-m", "adapters.zetta.native", "--rollout", str(request_path), "--", *argv,
        ]
    atomic_write_json(manifest_path, manifest, overwrite=True)
    preregistration_path = root / "preregistration.json"
    preregistration = read_json(preregistration_path)
    preregistration.update(manifest_sha256=canonical_sha256(manifest), manifest_file_sha256=file_sha256(manifest_path))
    atomic_write_json(preregistration_path, preregistration, overwrite=True)

    store = CampaignStore(root)
    store.initialize(CampaignManifest.from_dict(manifest))
    return run_campaign(request, config, source, store, queue)


def run_campaign(request, config, source, store, queue):
    from zetta.evolution.jsonio import canonical_sha256, read_json
    from zetta.evolution.lifecycle import promote_and_complete
    from zetta.evolution.models import CampaignPhase
    from zetta.evolution.supervisor import EvolutionSupervisor
    from .compat.runtime import serve

    root = store.root
    task = request["task"]
    supervisor = EvolutionSupervisor(campaign_root=root, queue_root=queue, worker_hosts=("gym",),
                                     tool_catalog=read_json(root / "tool-catalog.json"), model=config["llm"]["model"])
    workspace = request.get("workspace")
    submitted = set()
    with serve(None, config["llm"]["base_url"]) as (url, token):
        configure_llm(config, url, token)
        worker = subprocess.Popen(
            [sys.executable, "-m", "zetta.evolution.cli", "worker", "--queue-root", str(queue), "--host", "gym"],
            cwd=source, start_new_session=True,
        )
        try:
            while True:
                state = store.state()
                phase = CampaignPhase(state["phase"])
                if phase == CampaignPhase.PROMOTE:
                    # Finish this campaign without enqueueing an unassigned next generation.
                    promote_and_complete(campaign_root=root)
                    break
                if phase == CampaignPhase.COMPLETE:
                    break
                if worker.poll() is not None:
                    raise RuntimeError(f"Zetta queue worker exited with status {worker.returncode}")
                if phase == CampaignPhase.SAME_SEED_GATE and workspace:
                    candidate_id = state["candidate_sha256"]
                    if candidate_id not in submitted:
                        bundle = root / "candidates" / candidate_id / "bundle.json"
                        if canonical_sha256(read_json(bundle)) != candidate_id:
                            raise ValueError("candidate artifact digest mismatch")
                        call_evaluation({"type": "agent", "candidate_id": candidate_id, "summary": "Zetta bundle"},
                                        bundle_evaluation_request(task, bundle, workspace))
                        submitted.add(candidate_id)
                report = supervisor.step()
                print(json.dumps(report, ensure_ascii=False, default=str), flush=True)
                if report.get("action") == "rollout_blocked_on_infrastructure":
                    raise RuntimeError("Zetta exhausted its rollout attempts; see the campaign queue")
                if report.get("action", "").startswith("waiting_"):
                    time.sleep(2)
        finally:
            if worker.poll() is None:
                terminate_process(worker)
    write_json(request["result_path"], store.status())
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--campaign", type=Path)
    modes.add_argument("--request", type=Path)
    modes.add_argument("--rollout", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    path = args.campaign or args.request or args.rollout
    request = json.loads(path.read_text(encoding="utf-8"))
    config = request["config"]
    if args.request:
        config = json.loads(Path(config).read_text(encoding="utf-8"))
    source = upstream_environment(config)

    def stop(_signum, _frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, stop)
    if args.request:
        return evaluate(request, config, source)
    if args.campaign:
        return campaign(request, config, source, path)
    forwarded = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    with stop_with_parent():
        return rollout(config, source, request["task"], forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
