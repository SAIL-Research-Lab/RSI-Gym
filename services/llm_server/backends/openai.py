from .base import Backend


class OpenAI(Backend):
    def headers(self, key, incoming):
        headers = {"Authorization": f"Bearer {key}"}
        lite = "x-openai-internal-codex-responses-lite"
        if incoming.get(lite) == "true":
            headers[lite] = "true"
        return headers

    def usage(self, body):
        body = body.get("response", body)
        usage = body.get("usage")
        if not usage:
            return {}
        if "input_tokens" in usage:
            cached = usage.get("input_tokens_details", {}).get("cached_tokens", 0)
            return {"input": usage["input_tokens"] - cached,
                    "cached_input": cached, "output": usage.get("output_tokens", 0)}
        cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        return {"input": usage.get("prompt_tokens", 0) - cached,
                "cached_input": cached, "output": usage.get("completion_tokens", 0)}
