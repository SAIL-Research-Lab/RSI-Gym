"""YAML parameters and credential names shared by command-line entrypoints."""
import os
from pathlib import Path

import yaml

from services.tooling import provider_config


def safe_config(value):
    if isinstance(value, dict):
        return {key: ("<redacted>" if (key.lower() in {"key", "authorization"} or any(word in key.lower() for word in
                ("password", "secret", "token", "api_key"))) and not key.endswith("_env")
                else safe_config(item)) for key, item in value.items()}
    if isinstance(value, list):
        return [safe_config(item) for item in value]
    return value


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("experiment configuration must be a mapping")
    return config


def load_task_config(config):
    """Load the selected task's seed partitions from the benchmark configuration."""
    tasks = config["tasks"]
    path = Path(__file__).resolve().parents[2] / "configs" / "benchmarks" / f"{tasks['benchmark']}.yaml"
    seeds = load_config(path)["tasks"][tasks["names"][0]]
    return {**config, "tasks": {**tasks, "seeds": seeds}}


def experiment_config(experiment, deployment, *, execution=None):
    """Resolve public deployment defaults without copying upstream credentials into an experiment."""
    config = dict(experiment)
    config["artifacts"] = experiment.get("artifacts", "download")
    if config["artifacts"] not in {"download", "share"}:
        raise ValueError("artifacts must be download or share")
    sandbox = experiment.get("sandbox", {})
    backend = execution or sandbox.get("backend", "local")
    if backend not in {"local", "harbor"}:
        raise ValueError("execution must be local or harbor")
    harbor = deployment.get("sandbox", {}).get("harbor", {}) if backend == "harbor" else {}
    config["sandbox"] = {**harbor, **sandbox, "backend": backend}
    urls = {}
    for name, port, suffix in (("robot", 8500, ""), ("llm", 8400, "/v1")):
        section = deployment.get(name, {})
        host = section.get("host", "127.0.0.1")
        if host in {"0.0.0.0", "::"}:
            host = "127.0.0.1"
        elif ":" in host:
            host = f"[{host}]"
        urls[name] = section.get("client_url", f"http://{host}:{section.get('port', port)}{suffix}")
    overrides = experiment.get("services", {})
    config["services"] = {**urls, **overrides}
    config["provider"] = provider_config(deployment.get("provider"), experiment.get("provider"))
    llm = experiment.get("llm") or {}
    if backend == "harbor":
        # Harbor shares the host network. Only forward the two agent services.
        endpoints = {**urls, **harbor.get("services", {})}
        endpoints.update({name: overrides[name] for name in urls if name in overrides})
        if "base_url" in llm:
            endpoints["llm"] = llm["base_url"]
        config["sandbox"]["services"] = {**endpoints, **sandbox.get("services", {})}
    else:
        config["sandbox"].pop("services", None)
    if llm:
        gateway = deployment.get("llm", {})
        model = gateway.get("models", {}).get(llm.get("model"), {})
        config["llm"] = {"base_url": config["services"]["llm"],
                         **({"protocol": model["protocol"]} if "protocol" in model else {}), **llm}
    return config


def secret(name):
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"set environment variable {name}")
    return value
