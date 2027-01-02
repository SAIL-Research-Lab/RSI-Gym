"""Small correlation contexts and local duration records; never record request bodies."""
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import socket
import time
from uuid import uuid4

HEADER = "x-physical-rsi-context"
MODEL_ROUTE_HEADER = "x-physical-rsi-model-route"
FIELDS = {"experiment_id", "workspace_id", "trace_id", "run_id", "attempt_id", "request_id", "span_id",
          "parent_span_id", "job_id", "episode_id", "candidate_id", "complete_message"}
_current = ContextVar("physical_rsi_context", default=None)
_host = socket.gethostname()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def parse_context(value):
    if isinstance(value, str):
        if len(value) > 4096:
            raise ValueError("correlation context is too large")
        value = json.loads(value)
    if not isinstance(value, dict) or set(value) - FIELDS:
        raise ValueError("invalid correlation context fields")
    if any(not isinstance(item, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", item)
           for item in value.values()):
        raise ValueError("invalid correlation identity")
    return dict(value)


def current_context():
    value = _current.get()
    return dict(value) if value is not None else parse_context(os.environ.get("PHYSICAL_RSI_CONTEXT", "{}"))


def child_context(parent=None, *, request=False, **labels):
    parent = current_context() if parent is None else parse_context(parent)
    context = {key: value for key, value in parent.items() if key not in {"span_id", "parent_span_id"}}
    context.update(labels)
    context.setdefault("trace_id", uuid4().hex)
    context["span_id"] = uuid4().hex
    if parent.get("span_id"):
        context["parent_span_id"] = parent["span_id"]
    if request or "request_id" not in context:
        context["request_id"] = uuid4().hex
    return parse_context(context)


def headers(context=None):
    return {HEADER: json.dumps(current_context() if context is None else context)}


def append_record(path, record):
    if path is None:
        return
    path = Path(path)
    data = (json.dumps({"host": _host, "process_id": os.getpid(), **record}, ensure_ascii=True) + "\n").encode()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(descriptor, data)
        finally:
            os.close(descriptor)
    except OSError:
        logging.getLogger(__name__).warning("Unable to persist telemetry record")


class Span:
    def __init__(self, name, trace_file=None, *, parent=None, context=None, **attributes):
        self.name, self.path = name, trace_file
        self.context = parse_context(context) if context is not None else child_context(parent)
        self.attributes = attributes

    def __enter__(self):
        self.started_at, self.started = utc_now(), time.perf_counter()
        self.token = _current.set(self.context)
        return self

    def __exit__(self, kind, error, traceback):
        self.elapsed_ms = (time.perf_counter() - self.started) * 1000
        _current.reset(self.token)
        self.record = {"operation": self.name, "context": self.context,
                       "started_at": self.started_at, "finished_at": utc_now(),
                       "duration_ms": self.elapsed_ms, "status": "error" if kind else "ok",
                       **self.attributes}
        if kind:
            self.record["error_type"] = kind.__name__
        append_record(self.path, self.record)
