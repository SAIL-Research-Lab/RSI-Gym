"""Chat-completions client for the OpenAI-compatible model gateway.

Upstream ``capx.llm.client`` has neither streaming, a per-call timeout, nor the
``x-api-key`` header the gateway expects, so HarnessPAI owns this small client.
Long video calls stream (SSE) so gateway heartbeats keep the connection alive.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from datetime import datetime

import requests

__all__ = ["ModelQueryArgs", "query_model"]

_RETRY_STATUS = {404, 429, 500, 502, 503, 504}
_MAX_RETRIES = 10


@dataclass
class ModelQueryArgs:
    model: str
    server_url: str                  # full ``.../chat/completions`` URL
    api_key: str | None = None
    temperature: float = 0.2
    max_tokens: int = 4096
    timeout: float = 200.0
    stream: bool = False
    debug: bool = False


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _prompt_summary(prompt: list[dict]) -> tuple[str, int]:
    """All text parts of a (possibly multimodal) prompt, and its image count."""
    texts: list[str] = []
    n_images = 0
    for msg in prompt:
        content = msg.get("content")
        if isinstance(content, str):
            texts.append(content)
            continue
        for part in content or []:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                texts.append(part.get("text", ""))
            elif part.get("type") == "image_url":
                n_images += 1
    return "\n".join(texts), n_images


def _read_stream(response: requests.Response) -> dict:
    content: list[str] = []
    reasoning: list[str] = []
    for line in response.iter_lines():
        if not line:
            continue
        line = line.decode("utf-8") if isinstance(line, bytes) else line
        if not line.startswith("data: "):    # ":" lines are heartbeats
            continue
        data = line[6:]
        if data.strip() == "[DONE]":
            break
        try:
            delta = json.loads(data).get("choices", [{}])[0].get("delta", {})
        except (json.JSONDecodeError, IndexError, AttributeError):
            continue
        if delta.get("content"):
            content.append(delta["content"])
        rc = delta.get("reasoning_content") or delta.get("reasoning")
        if rc:
            reasoning.append(rc)
    return {"content": "".join(content), "reasoning": "".join(reasoning) or None}


def query_model(args: ModelQueryArgs, prompt: list[dict]) -> dict:
    """POST ``prompt`` and return ``{"content": str, "reasoning": str | None}``.

    Retries rate limits / 5xx / network errors with backoff, then raises.
    """
    payload = {
        "model": args.model,
        "messages": prompt,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    if args.stream:
        payload["stream"] = True
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        # the gateway accepts x-api-key; send Bearer too for other backends
        headers["Authorization"] = f"Bearer {args.api_key}"
        headers["x-api-key"] = args.api_key

    text, n_images = _prompt_summary(prompt)
    print(f"[{_ts()}] >>> LLM call START model={args.model} images={n_images} "
          f"text_chars={len(text)} timeout={args.timeout:.0f}s", flush=True)
    if args.debug:
        print(f"[{_ts()}]     prompt:\n{text[:8000]}", flush=True)

    start = time.time()
    response = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            response = requests.post(args.server_url, headers=headers, data=json.dumps(payload),
                                     timeout=args.timeout, stream=args.stream)
            if response.status_code not in _RETRY_STATUS:
                break
            reason = f"status {response.status_code}"
            rate_limited = response.status_code == 429
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            response, reason, rate_limited = None, f"{type(e).__name__}: {e}", False
        if attempt == _MAX_RETRIES:
            break
        sleep = (30 + random.uniform(-10, 30)) if rate_limited else (60 + random.uniform(-20, 60))
        print(f"[{_ts()}] !!! LLM retry {attempt + 1}/{_MAX_RETRIES} ({reason}); "
              f"sleeping {sleep:.0f}s", flush=True)
        time.sleep(sleep)

    if response is None:
        raise RuntimeError(f"model query failed after {_MAX_RETRIES} retries (network error)")
    response.raise_for_status()

    if args.stream:
        out = _read_stream(response)
    else:
        body = response.json()
        if args.debug:
            print(json.dumps(body, indent=2))
        try:
            message = body["choices"][0]["message"]
        except (KeyError, IndexError) as exc:
            raise RuntimeError(f"unexpected response format: {body}") from exc
        out = {"content": message["content"], "reasoning": message.get("reasoning")}
    print(f"[{_ts()}] <<< LLM call END took={time.time() - start:.1f}s", flush=True)
    return out
