"""Platform-issued attempt credentials and server-side execution constraints."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3

from .budget import DEFAULT_DATABASE
from .telemetry import parse_context

TOKEN_ENV = "PHYSICAL_RSI_EXECUTION_TOKEN"
TOKEN_HEADER = "x-physical-rsi-execution"
DATABASE_ENV = "PHYSICAL_RSI_EXECUTION_DATABASE"


class ExecutionDenied(PermissionError):
    pass


def credential_headers(token=None):
    token = os.environ.get(TOKEN_ENV) if token is None else token
    return {TOKEN_HEADER: token} if token else {}


def check_context(scope, context):
    context = parse_context(context)
    for name in ("experiment_id", "attempt_id", "workspace_id"):
        expected = scope["context"].get(name)
        if expected is not None and name in context and context[name] != expected:
            raise ExecutionDenied("execution context differs from its credential")
    return {**scope["context"], **context}


class ExecutionScopes:
    def __init__(self, database=None):
        self.database = Path(database or os.environ.get(DATABASE_ENV) or DEFAULT_DATABASE).resolve()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS execution_scopes (token_hash TEXT PRIMARY KEY, scope TEXT NOT NULL)")

    def issue(self, context, *, phase, tasks, seeds, job_id=None, trial_id=None):
        context = parse_context(context)
        if phase not in {"train", "evaluation"} or not context.get("experiment_id"):
            raise ValueError("execution scope requires an experiment and fixed phase")
        if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
            raise ValueError("execution seeds must be nonempty non-negative integers")
        scope = {"context": context, "phase": phase,
                 "tasks": [{k: task[k] for k in ("benchmark", "suite", "task_name")} for task in tasks],
                 "seeds": sorted(set(seeds)), "job_id": job_id, "trial_id": trial_id}
        token = secrets.token_urlsafe(32)
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("INSERT INTO execution_scopes VALUES (?,?)",
                       (hashlib.sha256(token.encode()).hexdigest(), json.dumps(scope)))
        return token

    def resolve(self, token):
        if not isinstance(token, str) or not token:
            raise ExecutionDenied("execution credential required")
        with closing(sqlite3.connect(self.database, timeout=30)) as db:
            row = db.execute("SELECT scope FROM execution_scopes WHERE token_hash=?",
                             (hashlib.sha256(token.encode()).hexdigest(),)).fetchone()
        if row is None:
            raise ExecutionDenied("invalid or expired execution credential")
        return json.loads(row[0])

    def revoke(self, token):
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("DELETE FROM execution_scopes WHERE token_hash=?", (hashlib.sha256(token.encode()).hexdigest(),))

    def register_policy(self, experiment, tasks):
        if not isinstance(experiment, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", experiment):
            raise ValueError("invalid experiment identity")
        if not isinstance(tasks, dict) or not isinstance(tasks.get("seeds"), dict):
            raise ValueError("experiment seed partitions are required")
        splits = tasks["seeds"]
        for name in ("train", "validation", "eval"):
            values = splits.get(name)
            if not isinstance(values, list) or any(type(seed) is not int or seed < 0 for seed in values):
                raise ValueError("seed partitions must contain non-negative integers")
        if (not splits["eval"] or not (splits["train"] or splits["validation"])
                or set(splits["eval"]) & (set(splits["train"]) | set(splits["validation"]))):
            raise ValueError("evaluation seeds must be nonempty and disjoint from training and validation")
        if (not isinstance(tasks.get("benchmark"), str) or not tasks["benchmark"]
                or not isinstance(tasks.get("names"), list) or not tasks["names"]
                or any(not isinstance(name, str) or "/" not in name for name in tasks["names"])):
            raise ValueError("experiment task assignment is required")
        encoded = json.dumps(tasks, sort_keys=True)
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS experiment_seed_policy (experiment TEXT PRIMARY KEY, tasks TEXT NOT NULL)")
            db.execute("INSERT OR IGNORE INTO experiment_seed_policy VALUES (?,?)", (experiment, encoded))
            if db.execute("SELECT tasks FROM experiment_seed_policy WHERE experiment=?", (experiment,)).fetchone()[0] != encoded:
                raise ValueError("registered task and seed partitions cannot change")
        return tasks


def _checked_seeds(values, allowed):
    if not isinstance(values, list) or not values:
        raise ValueError("execution requires an explicit seed or nonempty seeds list")
    selected = []
    for value in values:
        if type(value) is int:
            part = [value]
        elif isinstance(value, str) and re.fullmatch(r"\d+(?:-\d+)?", value):
            ends = list(map(int, value.split("-")))
            start, stop = ends[0], ends[-1]
            if stop < start or stop - start + 1 > len(allowed):
                raise ExecutionDenied(f"seed range {value!r} is descending or outside this execution's allowed set")
            part = range(start, stop + 1)
        else:
            raise ValueError(f"invalid seed format: {value!r}; use space-separated seeds "
                             "('--seeds 1 2 3') or an inclusive range ('--seeds 1-3'); "
                             "commas are not supported")
        if any(seed not in allowed for seed in part):
            raise ExecutionDenied(f"seed selection {value!r} is outside this execution's allowed set")
        selected.extend(part)
    return sorted(set(selected))


def authorize_execution(scope, arguments, *, phase):
    if scope["phase"] != phase or scope["job_id"] is not None or scope["trial_id"] is not None:
        raise ExecutionDenied("execution credential does not allow this endpoint")
    if {k: arguments.get(k) for k in ("benchmark", "suite", "task_name")} not in scope["tasks"]:
        raise ExecutionDenied("task is not assigned to this execution")
    if any(name.startswith("_") for name in arguments):
        raise ValueError("reserved execution argument")
    result = dict(arguments)
    if arguments.get("diagnostic"):
        if arguments["diagnostic"] != "audit_seeding":
            raise ExecutionDenied("unknown diagnostic seed scope")
        # Match the native audit's defaults as well as explicitly supplied seeds.
        defaults = ({"held_out": "1-50", "development": "51-70"} if arguments.get("check") == "distinct"
                    else {"seeds": "1,2,3,51,52,53"})
        for name, default in defaults.items():
            _checked_seeds(str(arguments.get(name) or default).split(","), scope["seeds"])
        return result
    if "seed" in arguments and "seeds" in arguments:
        raise ValueError("specify seed or seeds, not both")
    selected = _checked_seeds(arguments.get("seeds", [arguments.get("seed")]), scope["seeds"])
    interactive = phase == "train" and arguments.get("executor") == "asp"
    if ("seed" in arguments or interactive) and len(selected) != 1:
        raise ValueError("interactive AsP requires exactly one seed" if interactive
                         else "seed must select exactly one value")
    if phase == "evaluation" or ("seeds" in arguments and not interactive):
        result.pop("seed", None)
        result["seeds"] = selected
    else:
        result.pop("seeds", None)
        result["seed"] = selected[0]
    return result


def authorize_job(scope, record, *, control=False, trial_id=None):
    if scope["context"]["experiment_id"] != record["context"]["experiment_id"]:
        raise ExecutionDenied("job belongs to another experiment")
    if scope["trial_id"] == "active":
        if not control or scope["context"].get("candidate_id") != record["context"].get("candidate_id"):
            raise ExecutionDenied("policy credential only controls its candidate's active trial")
    elif scope["job_id"] is not None:
        if not control or scope["job_id"] != record["job_id"] or scope["trial_id"] != trial_id:
            raise ExecutionDenied("trial credential only controls its assigned trial")
    # The host platform collects both phases; method credentials stay restricted above.
    elif scope["phase"] == "train" and not record["metered"]:
        raise ExecutionDenied("training credentials cannot access evaluation jobs")
    elif (scope["phase"] == "train" and scope["context"].get("attempt_id") is not None
          and scope["context"]["attempt_id"] != record["context"].get("attempt_id")):
        raise ExecutionDenied("job belongs to another attempt")
