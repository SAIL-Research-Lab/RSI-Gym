"""Host ReWeave's physical graph search inside a Gym training attempt."""
import asyncio
from contextlib import ExitStack, closing
import fcntl
from functools import partial
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from reweave.cli.evolve import EvolutionConfiguration
from reweave.evolution.authoring import author
from reweave.evolution.authoring.author import NativeBundleAuthor
from reweave.evolution.authoring.config import AuthorPolicy
from reweave.evolution.authoring.workspace import claude_workspace_options as native_options
from reweave.evolution.bundle import AgentBundle, new_record_id
from reweave.evolution.contracts import EvaluationConditions, EvolutionProtocol, GraphPolicy, Instance
from reweave.evolution.graph.analysis import NativeGraphAnalysis
from reweave.evolution.runtime_manifest import RuntimeManifest, RuntimeResources
from reweave.evolution.search.engine import EvolutionWorkspace, GraphEvolution
from reweave.evolution.search.rollout import RolloutConfiguration, RolloutEvaluator, SharedInferenceServices
from reweave.planner.base import task_evidence_is_complete
from reweave.runtime.kernel import EpisodeLimits
from reweave.utils.persistence import atomic_json

from adapters.asp.env import EnvRPC

from .compat import ROBOTS, control_arguments, job_arguments
from .compat.env import identity, initialization_args, layout, validate_receipt
from .run import ReWeaveAdapter
from .workspace import HARNESS, activate, initial_snapshot, read_snapshot
from .compat.runtime import cli, gym_runtime


def instance_for(meta):
    task, init = identity(meta)
    return Instance(record_id=new_record_id(), task=task, initialization=init)


def replay(request):
    """Run an immutable candidate with the Gym-assigned seed and no offline search."""
    record, bundle = read_snapshot(request)
    root = Path(request["output_dir"]).resolve()
    memory = root / "memory"
    memory.mkdir(parents=True)
    runner = RolloutConfiguration(devices=(0,), arguments=tuple(record["arguments"]),
                                  memory_snapshot=str(memory), runtime_manifest=record["runtime"],
                                  episode_limits=record["limits"])
    atomic_json(root / "bundle.json", record["bundle"])
    atomic_json(root / "runtime.json", record["runtime"])
    atomic_json(root / "kernel.json", {"episode": record["limits"], "conditions": record["runtime"]["conditions"]})
    meta = layout(request)
    args = runner.validate_arguments(instance_for(meta), directory=root, memory=memory, device=0)
    with gym_runtime(request):
        sys.argv = ["reweave", *args]
        code = cli.main()
    episode = root / "episode"
    transcript, = episode.glob("transcript_*.json")
    receipt = json.loads(transcript.read_bytes())
    validate_receipt(meta, receipt, episode)
    success = receipt["official_success"]
    if receipt["bundle_id"] != bundle.record_id or type(success) is not bool:
        raise ValueError("ReWeave result does not match the frozen candidate and environment")
    termination = receipt["termination_class"]
    return {"task": request["task"], "seed": request["seed"], "bundle_id": bundle.record_id,
            "execution_ok": code == 0 and task_evidence_is_complete(termination),
            "task_success": success, "termination": termination}


class GymEvaluator(RolloutEvaluator):
    """Use the Gym worker and retain upstream leases and evidence checks."""

    def __init__(self, *args, request_path, initial_job, cleanup, seeds, **kwargs):
        super().__init__(*args, **kwargs)
        self.request_path = request_path
        self.initial_job = initial_job
        self.cleanup = cleanup
        self.seeds = seeds

    def _close_once(self, request, directory):
        # NFS requires a writable descriptor for LOCK_EX. Lock the same inode
        # as upstream without creating, truncating or changing the launch record.
        with (directory / "launch.json").open("r+b") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX)
            published = self._published_result(request, directory)
            return published if published is not None else self._close(request, directory)

    async def __call__(self, request, bundle, directory, *, before_launch):
        # The capture job occupies a Gym slot until the first layout finishes.
        first = request.instance.record_id == next(iter(self.seeds))
        try:
            return await super().__call__(request, bundle, directory, before_launch=before_launch)
        finally:
            if first and self.initial_job:
                try:
                    self.cleanup()
                finally:
                    self.initial_job = None

    async def _launch(self, request, directory, command, started, device, slot, lease_fd, before_launch):
        seed = self.seeds[request.instance.record_id]
        command = [sys.executable, "-m", "adapters.reweave.compat.runtime", str(self.request_path), str(directory), str(seed)]
        if self.initial_job and request.instance.record_id == next(iter(self.seeds)):
            command.append(self.initial_job["job_id"])
        return await super()._launch(request, directory, command, started, device, slot, lease_fd, before_launch)


class GymSearch(GraphEvolution):
    """Offer each fully measured Harness once, without feeding evaluation results into search."""

    def __init__(self, *args, experiment, **kwargs):
        super().__init__(*args, **kwargs)
        self.experiment = experiment

    async def _evaluate_candidate(self, state, bundle, attempt_group):
        records = await super()._evaluate_candidate(state, bundle, attempt_group)
        if (self.experiment["method"]["evolution"]["publish"]
                and records and all(r.failure_origin in {"none", "agent"} for r in records)):
            activate(self.experiment, bundle, self.evaluator.configuration)
            ReWeaveAdapter().propose(self.experiment["evaluation"], candidate_id=bundle.record_id,
                                     version=attempt_group, summary="Measured ReWeave Harness")
        return records


def capture(request, root):
    method = request["method"]
    meta = layout(request)
    search = method["evolution"]
    seeds = search.get("dev_seeds", [request["seed"]])
    instances = tuple(instance_for(layout({**request, "seed": s})) for s in seeds)
    limits = EpisodeLimits(program_calls=None, gateway_calls=None, wall_time_s=method["planner_timeout_s"] or None)
    conditions = EvaluationConditions(
        program_calls=None, gateway_calls=None, wall_time_s=limits.wall_time_s,
        physical_steps=meta["max_episode_steps"], wait_steps=meta["wait_steps"],
        model_requests=method["max_turns"], controller_request_unit="native_turn",
        adaptation_mode="static", repetition=0, model_sampling={"reasoning_effort": method["reasoning_effort"]})
    robot = ROBOTS[request["task"]["benchmark"]]
    resources = RuntimeResources(models={"vla": "RLinf Pi0.5"}, environment={"robot": robot.environment},
                                 routes={"planner": request["model"], "author": request["model"]})
    root.mkdir(parents=True, exist_ok=True)
    initial = root / "initial"
    memory = root / "memory"
    memory.mkdir()
    atomic_json(root / "limits.json", {"episode": limits.model_dump(mode="json"),
                                      "conditions": conditions.model_dump(mode="json")})
    atomic_json(root / "resources.json", resources.model_dump(mode="json"))
    fixed = ("--robot", robot.name, *robot.arguments, "--planner", "native", "--native-provider", "claude",
             "--model", request["model"], "--reasoning-effort", method["reasoning_effort"],
             "--max-turns", str(conditions.model_requests), "--planner-timeout-s", str(method["planner_timeout_s"]),
             "--max-episode-steps", str(conditions.physical_steps), "--wait-steps", str(meta["wait_steps"]))
    with gym_runtime({**request, "capture": True}):
        sys.argv = ["reweave", *fixed, *initialization_args(meta),
                    "--cuda-device", "0", "--memory-profile", "local",
                    "--memory-dir", str(memory), "--output-dir", str(root / "capture"),
                    "--kernel-limits", str(root / "limits.json"), "--runtime-resources", str(root / "resources.json"),
                    "--capture-bundle", str(initial)]
        if cli.main() != 0:
            raise RuntimeError("ReWeave could not capture the initial Harness")
    bundle = AgentBundle.model_validate_json((initial / "bundle.json").read_bytes())
    manifest = RuntimeManifest.model_validate_json((initial / "runtime.json").read_bytes())
    if (Path(request["workspace"]) / HARNESS).is_file():
        source = initial_snapshot(request, control_arguments(request["task"]))
        inherited = AgentBundle.model_validate(source["bundle"])
        bundle = bundle.model_copy(update={"record_id": new_record_id(), "context": inherited.context,
                                          "workflows": inherited.workflows, "loop": inherited.loop})
    connections = request["connections"]
    shared = SharedInferenceServices(device=0, vla_endpoint=connections["vla"], sam3_endpoint=connections["sam3"])
    runner = RolloutConfiguration(devices=(0,), arguments=fixed, memory_snapshot=str(initial / "memory"),
                                  rollouts_per_device=search.get("workers", 1), shared_inference_services=(shared,),
                                  runtime_manifest=manifest, episode_limits=limits)
    for instance in instances:
        runner.validate_arguments(instance, directory=root / "preflight", memory=initial / "memory", device=0,
                                  repository=Path(request["workspace"]))
    protocol = EvolutionProtocol(
        record_id=new_record_id(), execution_id=manifest.execution_id, manifest_id=new_record_id(),
        graph=GraphPolicy(analysis_wall_time_s=search.get("analysis_wall_time_s")),
        author_wall_time_s=search.get("author_wall_time_s"),
        dev=instances, execution=conditions, infrastructure_retries=0,
        target_success_rate=1.0,
        **{key: search[key] for key in ("max_rounds", "max_authors_per_round") if key in search})
    policy = AuthorPolicy(author="claude_code", model=request["model"])
    config = EvolutionConfiguration(method="physical_graph_evolution", baseline=bundle.model_dump(mode="json"),
                                    protocol=protocol.model_dump(mode="json"), runner=runner.model_dump(mode="json"),
                                    author=policy.model_dump(mode="json"))
    workspace = EvolutionWorkspace(root, bundle, protocol)
    with workspace.transaction():
        atomic_json(root / "configuration.json", config.model_dump(mode="json"))
        workspace.put_bundle(bundle)
    return workspace, runner, policy


def restore(request, path):
    """Resume the exact upstream protocol. Never invent a new receipt for an interrupted episode."""
    attempts = path.parent.parent
    previous = (attempts / request["method"]["_resume_attempt"]).resolve(strict=True)
    if previous.parent != attempts:
        raise ValueError("invalid ReWeave recovery directory")
    root = (previous / "native/evolution").resolve(strict=True)
    if not root.is_relative_to(previous):
        raise ValueError("ReWeave search must belong to the original attempt")
    config = EvolutionConfiguration.model_validate_json((root / "configuration.json").read_bytes())
    bundle = AgentBundle.model_validate(config.baseline)
    protocol = EvolutionProtocol.model_validate(config.protocol)
    runner = RolloutConfiguration.model_validate(config.runner)
    policy = AuthorPolicy.model_validate(config.author)
    return EvolutionWorkspace(root, bundle, protocol), runner, policy


def evolve(request, path):
    root = Path(request["output_dir"]).resolve() / "evolution"
    # Capturing the real toolkit needs the initial observation. Let V000 own that
    # same scene and its first reset so capture cannot create a failed zero-step trial.
    with ExitStack() as lease:
        if request["method"].get("_resume_attempt"):
            job = None
            workspace, runner, policy = restore(request, path)
        else:
            training = lease.enter_context(closing(EnvRPC(request, arguments=job_arguments(request["task"]))))
            job = training.control.job
            workspace, runner, policy = capture({**request, "robot_job": job}, root)
        seeds = request["method"]["evolution"].get("dev_seeds", [request["seed"]])
        mapping = {instance.record_id: seed for instance, seed in zip(workspace.protocol.dev, seeds, strict=True)}
        for instance in workspace.protocol.dev:
            meta = layout({**request, "seed": mapping[instance.record_id]})
            if instance.initialization != instance_for(meta).initialization:
                raise ValueError("development layouts differ from the original ReWeave protocol")
        evaluator = GymEvaluator(runner, repository=Path(request["workspace"]), workspace=root,
                                 request_path=path, initial_job=job, cleanup=lease.close, seeds=mapping)
        return search(request, workspace, runner, policy, evaluator)


def author_options(cleanup, workspace, output, control, **kwargs):
    """Keep Claude's per-user temporary files off UID-mapped network storage."""
    options = native_options(workspace, output, control, **kwargs)
    if Path(options["env"]["TMPDIR"]).stat().st_uid == os.getuid():
        return options
    # Only expose a new private directory to this launcher, never the host temp root.
    scratch = Path(cleanup.enter_context(TemporaryDirectory(prefix="reweave-"))).resolve()
    if scratch.stat().st_uid != os.getuid():
        raise RuntimeError("ReWeave needs a local temporary directory owned by the current user")
    path = control / "workspace.json"
    config = json.loads(path.read_bytes())
    config["readable"].append(str(scratch))
    config["writable"].append(str(scratch))
    config["env"]["CLAUDE_CODE_TMPDIR"] = str(scratch)
    options["env"]["CLAUDE_CODE_TMPDIR"] = str(scratch)
    atomic_json(path, config)
    return options


def search(request, workspace, runner, policy, evaluator):
    root = workspace.root
    settings = dict(bundle_loader=workspace.bundle, policy=policy, evidence_workspace=root / "evidence",
                    runtime_manifest=runner.runtime_manifest)
    analyzer = NativeGraphAnalysis(**settings, native_runtime_root=root / "graph_session/runtime")
    engine = GymSearch(workspace, NativeBundleAuthor(**settings), evaluator, analyzer=analyzer,
                       recover=bool(request["method"].get("_resume_attempt")), experiment=request)
    with ExitStack() as cleanup:
        cleanup.callback(setattr, author, "claude_workspace_options", author.claude_workspace_options)
        author.claude_workspace_options = partial(author_options, cleanup)
        state = asyncio.run(engine.run())
    report = json.loads((root / "report.json").read_bytes())
    best = report["best_version"]
    measured = best is not None and report["scores"][best]["complete"]
    if measured:
        activate(request, workspace.bundle(state["versions"][best]["bundle_id"]), runner)
    return {"task": request["task"], "seed": request["seed"], "execution_ok": state["completed"] and measured,
            "versions": len(state["versions"]), "stop_reason": state["stop_reason"],
            "best_version": report["best_version"], "dev_target_reached": report["target_reached"],
            "report": str(root / "report.json")}
