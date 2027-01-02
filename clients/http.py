"""Small HTTP client shared by native interface adapters."""
import json
import os
import socket
import time
from contextlib import contextmanager
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from services.common.telemetry import Span, child_context, headers as context_headers
from services.common.execution_scope import credential_headers


class RequestError(RuntimeError):
    def __init__(self, status, body):
        self.status = status
        try:
            self.detail = json.loads(body).get("detail")
        except (ValueError, AttributeError):
            self.detail = None
        super().__init__(f"HTTP {status}: {body}")


class MeasuredResponse:
    def __init__(self, response, span):
        self.response, self.span = response, span

    def read(self, *args):
        started = time.perf_counter()
        data = self.response.read(*args)
        values = self.span.attributes
        values["body_read_ms"] = values.get("body_read_ms", 0) + (time.perf_counter() - started) * 1000
        values["response_bytes"] = values.get("response_bytes", 0) + len(data)
        return data

    def __getattr__(self, name):
        return getattr(self.response, name)


class HttpClient:
    def __init__(self, url, *, execution_token=None):
        self.url = url.rstrip("/")
        self.execution_token = execution_token

    @contextmanager
    def open(self, path, data=None, method=None):
        headers = {"Content-Type": "application/json"}
        context = child_context(request=True)
        headers.update(context_headers(context))
        headers.update(credential_headers(self.execution_token))
        url = urlsplit(self.url + path)
        # Avoid Docker Desktop's failed IPv6 connection before its IPv4 fallback.
        if url.scheme == "http" and url.hostname == "host.docker.internal":
            headers["Host"] = url.netloc
            url = url._replace(netloc=url.netloc.replace(url.hostname, socket.gethostbyname(url.hostname), 1))
        request = Request(url.geturl(), data=None if data is None else json.dumps(data).encode(), headers=headers, method=method)
        with Span("http.request", os.environ.get("PHYSICAL_RSI_TRACE_FILE"), context=context,
                  method=request.get_method(), path=path.split("?", 1)[0]) as span:
            try:
                with urlopen(request, timeout=7200) as response:
                    span.attributes["http_status"] = response.status
                    span.attributes["headers_ms"] = (time.perf_counter() - span.started) * 1000
                    yield MeasuredResponse(response, span)
            except HTTPError as error:
                span.attributes["http_status"] = error.code
                raise RequestError(error.code, error.read().decode(errors="replace")) from error

    def request(self, path, data=None, method=None):
        with self.open(path, data, method) as response:
            return json.load(response)
