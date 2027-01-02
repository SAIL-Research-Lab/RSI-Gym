"""Native OpenAI/Anthropic gateway with shared experiment token metering."""
import argparse
import asyncio
import base64
from contextlib import asynccontextmanager
from io import BytesIO
import json
import time
from pathlib import Path

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from PIL import Image

from services.common.config import load_config, secret
from services.common.budget import Budget, BudgetExceeded, resource_routes
from services.common.telemetry import HEADER, MODEL_ROUTE_HEADER, parse_context, child_context, utc_now, append_record
from .backends.openai import OpenAI
from .backends.anthropic import Anthropic


UPSTREAM_RETRY_STATUSES = {400, 429, 500, 502, 503, 504}
UPSTREAM_STATUS_RETRIES = 2


def _upstream_trace(attempt):
    """Time one HTTPX exchange without retaining headers, payloads or exception text."""
    starts = {}

    async def trace(event, info):
        phase, _, state = event.rpartition(".")
        phase = phase.rsplit(".", 1)[-1]
        if phase not in {"connect_tcp", "start_tls", "send_request_headers", "send_request_body",
                         "receive_response_headers", "receive_response_body"}:
            return
        if state == "started":
            starts[phase] = time.perf_counter()
        elif phase in starts:
            attempt[phase + "_ms"] = (time.perf_counter() - starts.pop(phase)) * 1000
            if state == "failed":
                attempt["failed_phase"] = phase
            elif phase == "send_request_body":
                attempt["body_sent_at"] = utc_now()
            elif phase == "receive_response_headers":
                attempt["headers_received_at"] = utc_now()

    return trace


def _compress_images(items):
    """Compress inline RGB camera frames in messages and tool outputs only."""
    count = 0
    if not isinstance(items, list):
        return count
    for item in items:
        if not isinstance(item, dict):
            continue
        count += _compress_images(item.get("content")) + _compress_images(item.get("output"))
        kind = item.get("type")
        if kind == "image":
            target, key = item.get("source"), "data"
            if not isinstance(target, dict) or target.get("type") != "base64" or target.get("media_type") != "image/png":
                continue
            prefix = ""
        elif kind in ("input_image", "image_url"):
            target, key = (item, "image_url") if kind == "input_image" else (item.get("image_url"), "url")
            prefix = "data:image/png;base64,"
        else:
            continue
        data = target.get(key) if isinstance(target, dict) else None
        if not isinstance(data, str) or not data.startswith(prefix):
            continue
        try:
            raw = base64.b64decode(data[len(prefix):], validate=True)
            with Image.open(BytesIO(raw), formats=["PNG"]) as image:
                if image.mode != "RGB" or image.is_animated or "transparency" in image.info:
                    continue
                buffer = BytesIO()
                image.save(buffer, "JPEG", quality=85)
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
            continue
        if buffer.tell() < len(raw):
            target[key] = prefix.replace("png", "jpeg") + base64.b64encode(buffer.getvalue()).decode("ascii")
            if kind == "image":
                target["media_type"] = "image/jpeg"
            count += 1
    return count


def create_app(models, *, budget, transport=None, trace_dir=None):
    for alias, entry in models.items():
        upstream_model = entry.get("upstream_model")
        if not isinstance(upstream_model, str) or not upstream_model.strip():
            raise ValueError(f"llm.models.{alias}.upstream_model must be a non-empty string")

    timeout = httpx.Timeout(180, connect=10, read=240)
    client = httpx.AsyncClient(timeout=timeout, transport=transport, trust_env=False,
                               limits=httpx.Limits(max_connections=100, max_keepalive_connections=100,
                                                   keepalive_expiry=60))
    protocols = {"openai": OpenAI(), "anthropic": Anthropic()}

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(title="llm-server", lifespan=lifespan)
    app.state.budget = budget

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def catalog():
        return {"object": "list", "data": [{"id": name, "protocol": entry["protocol"],
                "capabilities": entry.get("capabilities", [])} for name, entry in models.items()]}

    app.include_router(resource_routes(budget))

    def write_report(audit):
        started = time.perf_counter()
        if audit.get("experiment"):
            try:
                budget.report(audit["experiment"], audit["context"]["span_id"], audit["usage_status"])
            except Exception as exc:
                audit.update(status="error", usage_status="unrecorded", metering_error=type(exc).__name__)
        audit["timings"]["final_report_ms"] = (time.perf_counter() - started) * 1000
        audit["finished_at"] = utc_now()
        audit["duration_ms"] = (time.perf_counter() - audit.pop("clock")) * 1000
        if trace_dir is not None:
            append_record(Path(trace_dir) / "requests" / (audit["context"]["span_id"] + ".jsonl"), audit)

    async def finish(audit):
        if audit.get("recorded"):
            return
        # SQLite also serializes simulation writes. Finish this request durably
        # without blocking the event loop or losing its report on disconnect.
        audit["recorded"] = True
        with anyio.CancelScope(shield=True):
            await asyncio.to_thread(write_report, audit)

    async def record_usage(audit, experiment, usage):
        if not usage:
            audit["usage_status"] = "unknown"
            return
        started = time.perf_counter()
        try:
            audit.update(usage=usage, tokens=sum(usage.values()), usage_status="unrecorded")
            await asyncio.to_thread(budget.record, experiment, audit["context"]["span_id"],
                {**usage, "tokens": audit["tokens"]}, ref="usage")
            audit["usage_status"] = "recorded"
        except ValueError as exc:
            raise HTTPException(502, "upstream returned invalid token quantities") from exc
        finally:
            audit["timings"]["usage_recording_ms"] = (time.perf_counter() - started) * 1000

    async def forward(request, protocol, suffix):
        try:
            context = child_context(parse_context(request.headers.get(HEADER, "{}")))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        audit = {"operation": "llm.request", "context": context, "started_at": utc_now(),
                 "clock": time.perf_counter(), "endpoint": suffix, "status": "ok", "timings": {},
                 "usage_status": "unknown"}
        try:
            response = await forward_request(request, protocol, suffix, audit)
            audit["http_status"] = response.status_code
            response.headers[HEADER] = json.dumps(context)
            if not isinstance(response, StreamingResponse):
                await finish(audit)
            return response
        except BudgetExceeded as exc:
            audit.update(status="error", http_status=429, error_type=type(exc).__name__,
                         stop_reason="budget_exhausted")
            await finish(audit)
            raise HTTPException(429, str(exc)) from exc
        except ValueError as exc:
            audit.update(status="error", http_status=400, error_type=type(exc).__name__)
            await finish(audit)
            raise HTTPException(400, str(exc)) from exc
        except BaseException as exc:
            audit.update(status="error", error_type=type(exc).__name__)
            if isinstance(exc, HTTPException):
                audit["http_status"] = exc.status_code
            elif isinstance(exc, Exception):
                audit["http_status"] = 500
            await finish(audit)
            raise

    async def forward_request(request, protocol, suffix, audit):
        started = time.perf_counter()
        experiment = await asyncio.to_thread(budget.scope, audit["context"])
        audit["timings"]["experiment_lookup_ms"] = (time.perf_counter() - started) * 1000
        payload = await request.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("model"), str):
            raise HTTPException(400, "model must be a string")
        model = request.headers.get(MODEL_ROUTE_HEADER, payload["model"])
        audit["model"] = model
        entry = models.get(model)
        if entry is None or (MODEL_ROUTE_HEADER in request.headers and entry["upstream_model"] != payload["model"]):
            raise HTTPException(400, "invalid route for requested model")
        if not entry["base_url"]:
            raise HTTPException(503, "model upstream base_url is not configured")
        payload["model"] = entry["upstream_model"]
        audit["upstream_model"] = entry["upstream_model"]
        counting = suffix.endswith("count_tokens")
        if counting:
            audit["usage_status"] = "not_applicable"
        else:
            await asyncio.to_thread(budget.check, experiment, "tokens")
        adapter = protocols[protocol]
        if suffix == "/chat/completions" and payload.get("stream"):
            payload["stream_options"] = {**payload.get("stream_options", {}), "include_usage": True}
        try:
            upstream_key = secret(entry["api_key"])
        except ValueError as exc:
            raise HTTPException(503, "model upstream credential is not configured") from exc
        compression_started = time.perf_counter()
        images = await asyncio.to_thread(_compress_images, payload.get("input", payload.get("messages")))
        audit["timings"]["image_compression_ms"] = (time.perf_counter() - compression_started) * 1000
        if images:
            audit["png_to_jpeg"] = images
        if not counting:
            pending_started = time.perf_counter()
            await asyncio.to_thread(budget.report, experiment, audit["context"]["span_id"], "pending")
            audit["timings"]["pending_report_ms"] = (time.perf_counter() - pending_started) * 1000
            audit["experiment"] = experiment
        upstream_started = time.perf_counter()
        audit["upstream_attempts"] = []
        for retry in range(UPSTREAM_STATUS_RETRIES + 1):
            attempt = {}
            audit["upstream_attempts"].append(attempt)
            try:
                outgoing = client.build_request("POST", entry["base_url"].rstrip("/") + suffix,
                    headers=adapter.headers(upstream_key, request.headers), json=payload,
                    extensions={"trace": _upstream_trace(attempt)})
                audit["upstream_request_bytes"] = len(outgoing.content)
                upstream = await client.send(outgoing, stream=True)
            except httpx.HTTPError as exc:
                # A failed connection never sent the request body. Retrying a
                # read/write failure could duplicate generation or billing.
                attempt["error_type"] = type(exc).__name__
                if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)) and retry < UPSTREAM_STATUS_RETRIES:
                    await asyncio.sleep(2 ** retry)
                    continue
                audit["upstream_error_type"] = type(exc).__name__
                raise HTTPException(502, "upstream model unavailable") from exc
            attempt["http_status"] = upstream.status_code
            if upstream.status_code not in UPSTREAM_RETRY_STATUSES or retry == UPSTREAM_STATUS_RETRIES:
                break
            await upstream.aclose()
            audit["upstream_status_retries"] = retry + 1
            await asyncio.sleep(2 ** retry)
        audit["upstream_http_status"] = upstream.status_code
        if upstream.status_code >= 400:
            audit["status"] = "error"
        if upstream.status_code >= 400 or not payload.get("stream"):
            try:
                content = await upstream.aread()
                audit["timings"]["upstream_ms"] = (time.perf_counter() - upstream_started) * 1000
                if upstream.status_code in {401, 403}:
                    raise HTTPException(502, "upstream rejected gateway credential")
                if not counting:
                    try:
                        body = json.loads(content)
                        usage = adapter.usage(body)
                    except (ValueError, AttributeError, TypeError) as exc:
                        if upstream.status_code == 200:
                            raise HTTPException(502, "upstream returned invalid usage") from exc
                        body, usage = {}, {}
                    audit.update(upstream_request_id=body.get("id"), actual_model=body.get("model"))
                    await record_usage(audit, experiment, usage)
                    if upstream.status_code == 200 and not usage:
                        raise HTTPException(502, "upstream did not report usage")
                return Response(content, status_code=upstream.status_code,
                                media_type=upstream.headers.get("content-type", "application/json"))
            finally:
                await upstream.aclose()

        complete_message = (suffix in {"/messages", "/responses", "/chat/completions"}
                            and audit["context"].get("complete_message") == "1")
        if complete_message:
            audit["complete_message"] = True

        async def stream():
            reported_usage, pending, event_data = {}, b"", []
            completed = response_completed = False

            def event():
                nonlocal response_completed
                if not event_data:
                    return
                data = b"\n".join(event_data)
                event_data.clear()
                if data == b"[DONE]":
                    if complete_message and suffix == "/chat/completions":
                        response_completed = True
                    return
                body = json.loads(data)
                if not isinstance(body, dict):
                    return
                if body.get("error") or body.get("type") in {"error", "response.failed", "response.incomplete"}:
                    audit.update(status="error", error_type="UpstreamStreamError")
                source = body.get("response", body.get("message", body))
                if not isinstance(source, dict):
                    source = body
                if suffix == "/responses" and body.get("type") == "response.completed" and source.get("usage"):
                    response_completed = True
                if complete_message and suffix == "/messages" and body.get("type") == "message_stop":
                    response_completed = True
                if body.get("type") == "response.failed":
                    error = source.get("error")
                    if not isinstance(error, dict):
                        error = {}
                    audit["upstream_error_code"] = error.get("code")
                    message = error.get("message")
                    if isinstance(message, str):
                        audit["upstream_error_message"] = message.replace(upstream_key, "<redacted>")
                    if request_id := upstream.headers.get("x-request-id"):
                        audit["upstream_http_request_id"] = request_id
                # Later events can revise earlier estimates and omit other counters.
                reported_usage.update(source.get("usage") or {})
                audit["upstream_request_id"] = source.get("id", audit.get("upstream_request_id"))
                audit["actual_model"] = source.get("model", audit.get("actual_model"))

            def feed(chunk, *, final=False):
                nonlocal pending
                pending += chunk
                if final:
                    pending += b"\n\n"
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    line = line.rstrip(b"\r")
                    if not line:
                        event()
                    elif line.startswith(b"data:"):
                        event_data.append(line[5:].lstrip())

            try:
                async for chunk in upstream.aiter_bytes():
                    audit["timings"].setdefault("first_byte_ms", (time.perf_counter() - upstream_started) * 1000)
                    feed(chunk)
                    yield chunk
                    completed = response_completed and audit["status"] == "ok"
                feed(b"", final=True)
                if complete_message and not response_completed and audit["status"] == "ok":
                    audit.update(status="error", error_type="IncompleteMessage")
                completed = audit["status"] == "ok"
            except BaseException as exc:
                # A client can close after receiving response.completed, before upstream EOF.
                completed = completed and audit["status"] == "ok" and isinstance(exc, asyncio.CancelledError)
                if not completed:
                    audit.update(status="error", error_type=type(exc).__name__)
                raise
            finally:
                audit["timings"]["upstream_ms"] = (time.perf_counter() - upstream_started) * 1000
                with anyio.CancelScope(shield=True):
                    try:
                        usage = adapter.usage({"usage": reported_usage})
                        await record_usage(audit, experiment, usage)
                        if usage and not completed:
                            audit["usage_status"] = "partial"
                        if not usage and "error_type" not in audit:
                            audit.update(status="error", error_type="MissingUsage")
                    except BaseException as exc:
                        audit.update(status="error", error_type=type(exc).__name__)
                        raise
                    finally:
                        try:
                            await upstream.aclose()
                        finally:
                            # Buffered responses are finalized by forward() with their actual HTTP status.
                            if not complete_message:
                                await finish(audit)

        if complete_message:
            # Keep the original SSE bytes private until the whole turn is available.
            body = bytearray()
            try:
                async for chunk in stream():
                    body.extend(chunk)
            except (httpx.HTTPError, ValueError) as exc:
                raise HTTPException(502, "upstream message interrupted") from exc
            if audit["status"] != "ok":
                raise HTTPException(502, "upstream message interrupted")
            return Response(bytes(body), media_type="text/event-stream")
        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await forward(request, "openai", "/chat/completions")

    @app.post("/v1/responses")
    async def responses(request: Request):
        return await forward(request, "openai", "/responses")

    @app.post("/v1/responses/compact")
    async def compact(request: Request):
        return await forward(request, "openai", "/responses/compact")

    @app.post("/v1/messages")
    async def messages(request: Request):
        return await forward(request, "anthropic", "/messages")

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        return await forward(request, "anthropic", "/messages/count_tokens")

    return app


def build_app(config):
    section = config["llm"]
    return create_app(section["models"], budget=Budget(config.get("budget", {})),
                      trace_dir=section.get("data_dir", "runs/llm-server"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Start LLM gateway")
    parser.add_argument("--config", default="configs/services.yaml")
    config = load_config(parser.parse_args(argv).config)
    import uvicorn
    uvicorn.run(build_app(config), host=config["llm"].get("host", "127.0.0.1"), port=config["llm"].get("port", 8400))


if __name__ == "__main__":
    main()
