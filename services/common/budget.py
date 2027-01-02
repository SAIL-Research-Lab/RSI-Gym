"""Experiment budgets, durable usage and private native-process reporting."""
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from threading import RLock, Thread
from urllib.request import Request, urlopen
from uuid import uuid4

from .telemetry import utc_now

RESOURCES = {"tokens", "physical_steps"}
DEFAULT_DATABASE = Path(__file__).resolve().parents[2] / "runs" / "metering.sqlite"


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """One local database shared by gateways; each experiment owns its own budget.

    record(..., enforce=True) admits an operation before it executes.
    Ordinary records preserve actual usage even when an in-flight call overshoots.
    """

    def __init__(self, budget=None, *, database=None):
        self.budget = dict(budget or {})
        self.database = Path(database or DEFAULT_DATABASE).resolve()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY, budget TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS usage (
                    experiment TEXT NOT NULL, source TEXT NOT NULL, ref TEXT NOT NULL,
                    quantities TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY (experiment, source, ref)
                );
                CREATE TABLE IF NOT EXISTS totals (
                    experiment TEXT NOT NULL, name TEXT NOT NULL, used INTEGER NOT NULL,
                    PRIMARY KEY (experiment, name)
                );
                CREATE TABLE IF NOT EXISTS reports (
                    experiment TEXT NOT NULL, source TEXT NOT NULL, status TEXT NOT NULL,
                    PRIMARY KEY (experiment, source)
                );
                CREATE TABLE IF NOT EXISTS archives (
                    experiment TEXT PRIMARY KEY, path TEXT NOT NULL
                );
            """)

    @contextmanager
    def _connection(self, experiment=None, *, check_same_thread=True):
        with closing(sqlite3.connect(self.database, timeout=360, check_same_thread=check_same_thread)) as db:
            if experiment is not None:
                row = db.execute("SELECT path FROM archives WHERE experiment=?", (experiment,)).fetchone()
                if row:
                    if not Path(row[0]).is_file():
                        raise FileNotFoundError(f"experiment metering archive missing: {row[0]}")
                    db.execute("ATTACH DATABASE ? AS archive", (row[0],))
            yield db

    @contextmanager
    def _connect(self, experiment=None):
        with self._connection(experiment) as db, db:
            yield db

    @staticmethod
    def _mirror(db, table, where, values):
        if any(row[1] == "archive" for row in db.execute("PRAGMA database_list")):
            db.execute(f"INSERT OR REPLACE INTO archive.{table} SELECT * FROM main.{table} WHERE {where}", values)

    @staticmethod
    def _experiment(db, experiment):
        row = db.execute("SELECT budget FROM experiments WHERE id=?", (experiment,)).fetchone()
        if row is None:
            raise ValueError("unknown experiment; initialize it through the experiment launcher")
        return json.loads(row[0])

    def register(self, experiment, *, budget=None, output_dir=None):
        if not isinstance(experiment, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", experiment):
            raise ValueError("invalid experiment identity")
        archive = None
        if output_dir is not None:
            root = Path(output_dir).resolve()
            if json.loads((root / "experiment.json").read_text())["experiment_id"] != experiment:
                raise ValueError("metering archive must belong to the registered experiment")
            archive = root / "metering.sqlite"
            if archive == self.database:
                raise ValueError("experiment archive must differ from the shared database")
            Budget(database=archive)
        configured_budget = self.budget if budget is None else dict(budget)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO experiments (id,budget,created_at) VALUES (?,?,?)",
                       (experiment, json.dumps(configured_budget, sort_keys=True), utc_now()))
            if budget is not None and self._experiment(db, experiment) != configured_budget:
                raise ValueError("an existing experiment's budget cannot change")
            if archive is not None:
                db.execute("ATTACH DATABASE ? AS archive", (str(archive),))
                for table, column in (("experiments", "id"), ("usage", "experiment"),
                                      ("totals", "experiment"), ("reports", "experiment")):
                    self._mirror(db, table, f"{column}=?", (experiment,))
                db.execute("INSERT INTO archives VALUES (?,?) ON CONFLICT(experiment) DO UPDATE SET path=excluded.path",
                           (experiment, str(archive)))
        return self.snapshot(experiment)

    def scope(self, context):
        experiment = context.get("experiment_id")
        if not experiment:
            raise ValueError("experiment_id is required for metered operations")
        with self._connect() as db:
            self._experiment(db, experiment)
        return experiment

    def check(self, experiment, resource):
        if resource not in RESOURCES:
            raise ValueError(f"unsupported budget resource: {resource}")
        with self._connect() as db:
            budget = self._experiment(db, experiment)
            row = db.execute("SELECT used FROM totals WHERE experiment=? AND name=?",
                             (experiment, resource)).fetchone()
        limit = budget.get(resource, -1)
        if limit != -1 and (row[0] if row else 0) >= limit:
            raise BudgetExceeded(f"{resource} budget exhausted")

    def record(self, experiment, source, usage, *, ref, enforce=False, _db=None):
        if not isinstance(usage, dict) or not usage:
            raise ValueError("usage must be a nonempty mapping")
        quantities = dict(usage)
        for name, count in quantities.items():
            if (type(count) not in {int, float} or count < 0 or count >= 2**63
                    or (type(count) is float and (not math.isfinite(count) or name in RESOURCES))):
                raise ValueError("usage must contain non-negative numbers; tokens and physical_steps must be integers")
        if not isinstance(source, str) or not source or not isinstance(ref, str) or not ref:
            raise ValueError("usage requires a source and a stable record reference")
        encoded = json.dumps(quantities, sort_keys=True, separators=(",", ":"))
        # ponytail: one local transaction per native tick; batch only if admission semantics survive.
        with (self._connect(experiment) if _db is None else _db) as db:
            db.execute("BEGIN IMMEDIATE")
            budget = self._experiment(db, experiment)
            previous = db.execute("SELECT quantities FROM usage WHERE experiment=? AND source=? AND ref=?",
                                  (experiment, source, ref)).fetchone()
            if previous:
                if previous[0] != encoded:
                    raise ValueError("usage reference reused with different quantities")
                return
            if enforce:
                for name, count in quantities.items():
                    limit = budget.get(name, -1)
                    if limit == -1:
                        continue
                    row = db.execute("SELECT used FROM totals WHERE experiment=? AND name=?",
                                     (experiment, name)).fetchone()
                    if (row[0] if row else 0) + count > limit:
                        raise BudgetExceeded(f"{name} budget exhausted")
            db.execute("INSERT INTO usage VALUES (?,?,?,?,?)", (experiment, source, ref, encoded, utc_now()))
            for name, count in quantities.items():
                db.execute("INSERT INTO totals VALUES (?,?,?) ON CONFLICT(experiment,name) "
                           "DO UPDATE SET used=used+excluded.used", (experiment, name, count))
            self._mirror(db, "usage", "experiment=? AND source=? AND ref=?", (experiment, source, ref))
            self._mirror(db, "totals", "experiment=?", (experiment,))

    @contextmanager
    def track(self, context, job_id, *, metered=True):
        """Own one job's reporting channel and enforce its experiment budget."""
        if not metered:
            yield None
            return
        experiment = self.scope(context)
        # The channel lock serializes writes from HTTP request threads.
        with self._connection(experiment, check_same_thread=False) as db, \
                _UsageChannel(self, experiment, job_id, db) as channel:
            yield channel

    def snapshot(self, experiment, job_id=None):
        """Select job usage when requested; remaining budget is experiment-wide."""
        with self._connect() as db:
            db.execute("BEGIN")
            budget = self._experiment(db, experiment)
            total = dict(db.execute("SELECT name, used FROM totals WHERE experiment=?", (experiment,)))
            reports = dict(db.execute("SELECT status, COUNT(*) FROM reports WHERE experiment=? GROUP BY status",
                                      (experiment,)))
            usage = dict(total)
            if job_id is not None:
                usage = {}
                for (encoded,) in db.execute("SELECT quantities FROM usage WHERE experiment=? AND source=?",
                                             (experiment, job_id)):
                    for name, count in json.loads(encoded).items():
                        usage[name] = usage.get(name, 0) + count
        usage = {name: int(value) if isinstance(value, float) and value.is_integer() else value
                 for name, value in usage.items()}
        return {"experiment_id": experiment, "budget": budget, "usage": usage,
                "reports": reports, "complete": not (reports.keys() - {"recorded"}),
                "remaining": {name: -1 if limit == -1 else max(0, limit - total.get(name, 0))
                              for name, limit in budget.items()}}

    def report(self, experiment, source, status):
        """Keep interrupted or incomplete upstream reports visible across restarts."""
        if status not in {"pending", "recorded", "unknown", "partial", "unrecorded"}:
            raise ValueError("invalid usage report status")
        with self._connect(experiment) as db:
            db.execute("BEGIN IMMEDIATE")
            self._experiment(db, experiment)
            db.execute("INSERT INTO reports VALUES (?,?,?) ON CONFLICT(experiment,source) "
                       "DO UPDATE SET status=excluded.status", (experiment, source, status))
            self._mirror(db, "reports", "experiment=? AND source=?", (experiment, source))


def resource_routes(budget):
    """Shared HTTP registration and queries; native integrations need no HTTP framework."""
    from fastapi import APIRouter, HTTPException, Request
    from .telemetry import HEADER, parse_context

    router = APIRouter()

    @router.post("/v1/experiments")
    def register(body: dict):
        try:
            if body.keys() - {"experiment_id", "budget", "tasks", "output_dir"}:
                raise ValueError("unsupported experiment registration fields")
            if "tasks" in body:
                from .execution_scope import ExecutionScopes
                ExecutionScopes(budget.database).register_policy(body.get("experiment_id"), body["tasks"])
            return budget.register(body.get("experiment_id"), budget=body.get("budget"),
                                   output_dir=body.get("output_dir"))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/v1/resources")
    def resources(request: Request):
        try:
            context = parse_context(request.headers.get(HEADER, "{}"))
            return budget.snapshot(budget.scope(context))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    return router


class _UsageChannel:
    """A private synchronous usage channel for native-process integrations."""

    def __init__(self, budget, experiment, job_id, db):
        self.budget, self.experiment, self.job_id = budget, experiment, job_id
        self.db = db
        self.errors, self.lock = [], RLock()
        self.closed = False

    def check(self):
        if self.errors:
            raise self.errors[0]

    def __enter__(self):
        meter, token = self, "/" + uuid4().hex

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != token:
                    self.send_error(404)
                    return
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    if not 0 < length <= 4096:
                        raise ValueError("invalid usage message size")
                    usage = json.loads(self.rfile.read(length))
                    with meter.lock:
                        meter.check()
                        if meter.closed:
                            raise InterruptedError("usage channel closed")
                        meter.budget.record(meter.experiment, meter.job_id, usage,
                                            ref=uuid4().hex, enforce=True, _db=meter.db)
                    body, status = b"{}", 200
                except Exception as exc:
                    with meter.lock:
                        meter.errors.append(exc)
                    body, status = json.dumps({"error": str(exc)}).encode(), 409
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        self.thread.start()
        self.env = {"PHYSICAL_RSI_USAGE_URL": f"http://127.0.0.1:{self.server.server_port}{token}"}
        return self

    def __exit__(self, kind, error, traceback):
        with self.lock:
            self.closed = True
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        if kind is None:
            self.check()


def emit_usage(**usage):
    """Native entry: report once and execute only after admission succeeds."""
    endpoint = os.environ.get("PHYSICAL_RSI_USAGE_URL")
    if not endpoint:
        raise RuntimeError("native execution requires the platform usage channel")
    request = Request(endpoint, data=json.dumps(usage).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=420) as response:
        response.read()
