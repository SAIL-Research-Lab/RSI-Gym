"""Episode timing and host-authored timeout results."""
from contextlib import contextmanager
import json
from pathlib import Path
import time

from services.common.artifacts import write_json
from .recording import execution_feedback


@contextmanager
def episode_phase(name, episode):
    started = time.monotonic()
    phases = getattr(episode.wrapper, "phases", None)
    if phases is not None:
        timing = {"phase": name, "started": started, "ended": None,
                  "run_dir": Path(episode.recording.root).resolve().relative_to(Path.cwd()).as_posix(),
                  "seed": episode.spec.seed, "max_steps": episode.spec.max_steps}
        phases.append(timing)
    try:
        yield started
    finally:
        if phases is not None:
            timing["ended"] = time.monotonic()


class EpisodeTimeout(TimeoutError):
    def __init__(self, timing, limit):
        self.timing = timing
        self.limit = limit
        self.result = None
        super().__init__(f"{timing['phase']} exceeded {limit}s for seed {timing['seed']}")


def phase_deadline(status, runner, received_at):
    """Use worker timestamps for completed phases, and a host deadline for a live phase."""
    for phase in status["phases"]:
        limit = runner.reset_timeout_s if phase["phase"] == "reset" else runner.max_episode_time_s
        if limit == -1:
            continue
        ended = phase["ended"]
        elapsed = (status["sampled_at"] if ended is None else ended) - phase["started"]
        if elapsed >= limit:
            raise EpisodeTimeout(phase, limit)
        if ended is None:
            return received_at + (limit - elapsed), phase, limit
    return None


def record_timeout(stage, timeout, policy_limit, *, cap):
    """Publish the supervisor's verdict after the expired worker has been retired."""
    info = timeout.timing
    run = (stage / info["run_dir"]).resolve()
    relative = run.relative_to(stage.resolve())
    policy = info["phase"] == "policy"
    reason = "time_limit" if policy else "reset_timeout"
    steps = run / "episode" / "steps.jsonl"
    count = 0
    if steps.is_file():
        with steps.open("rb") as stream:
            count = sum(line.endswith(b"\n") for line in stream)
    policy_result = "source/program-result.json" if cap else "policy-result.json"
    outcome = {"schema_version": "1.0", "seed": info["seed"], "execution_ok": False,
               "task_success": False if policy else None, "protocol_success": None,
               "termination_reason": reason,
               "max_episode_time_s": policy_limit, "max_episode_steps": info["max_steps"],
               "online_time_s": timeout.limit if policy else None, "steps_executed": count,
               "policy_result": policy_result, "environment_terminated": False, "environment_truncated": True,
               "error": {"type": "TimeoutError", "message": str(timeout)}}
    if cap:
        outcome["program_ok"] = False
    (run / policy_result).parent.mkdir(parents=True, exist_ok=True)
    write_json(run / policy_result, None)
    feedback = {"environment": {"seed": info["seed"], "task_success": outcome["task_success"]},
                **execution_feedback(run, outcome)}
    write_json(run / "feedback.json", feedback)
    write_json(run / "outcome.json", outcome)
    # A forced retirement preserves partial artifacts. A previous success seal would be stale.
    (run / "manifest.json").unlink(missing_ok=True)
    identity_file = run / "run.json"
    identity = json.loads(identity_file.read_text(encoding="utf-8")) if identity_file.exists() else {"seed": info["seed"]}
    write_json(identity_file, {**identity, "status": reason})
    timeout.result = {"exit_code": 1, "feedback": [{"run_dir": relative.as_posix(), **feedback}]}
    if cap:
        write_json(stage / "seed-result.json", {"seed": info["seed"], "run_dir": relative.as_posix(),
                   "ok": policy, "program_ok": False, "task_success": outcome["task_success"],
                   "termination_reason": reason, "error": str(timeout)})
        timeout.result["trials"] = [{"index": 0, "seed": info["seed"], "state": "failed",
                                     "outcome": (relative / "outcome.json").as_posix(), "error": str(timeout)}]
