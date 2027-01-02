"""OpenAI-compatible inference using an existing RSIGym model or rollout server."""
from __future__ import annotations

import httpx
import os
from services.common.telemetry import headers, Span, child_context


class LLMClient:
    def __init__(self, base_url, model):
        self.base_url, self.model = base_url.rstrip("/"), model

    def describe(self, *, expected_protocol=None):
        with httpx.Client(timeout=30) as client:
            response = client.get(f"{self.base_url}/models")
            response.raise_for_status()
            matches = [model for model in response.json()["data"] if model["id"] == self.model]
            if len(matches) != 1:
                raise ValueError(f"model is unavailable: {self.model}")
            if expected_protocol is not None and matches[0]["protocol"] != expected_protocol:
                raise ValueError("configured model protocol differs from the model catalog")
            return matches[0]

    def infer(self, messages, **options):
        if "model" in options or "stream" in options:
            raise ValueError("model binding is fixed and this inference endpoint is non-streaming")
        with Span("llm.client", os.environ.get("PHYSICAL_RSI_TRACE_FILE"), context=child_context(request=True), model=self.model), httpx.Client(timeout=None) as client:
            response = client.post(f"{self.base_url}/chat/completions",
                                   headers=headers(),
                                   json={"model": self.model, "messages": messages, **options})
            response.raise_for_status()
            return response.json()
