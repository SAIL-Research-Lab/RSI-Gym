from .base import Backend


class Anthropic(Backend):
    def headers(self, key, incoming):
        headers = {"x-api-key": key, "anthropic-version": incoming.get("anthropic-version", "2023-06-01")}
        if incoming.get("anthropic-beta"):
            headers["anthropic-beta"] = incoming["anthropic-beta"]
        return headers

    def usage(self, body):
        message = body.get("message", body)
        usage = message.get("usage", {})
        names = {"input_tokens": "input", "output_tokens": "output",
                 "cache_read_input_tokens": "cached_input", "cache_creation_input_tokens": "cache_write"}
        return {target: usage[source] for source, target in names.items() if source in usage}
