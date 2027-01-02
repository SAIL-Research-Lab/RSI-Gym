"""Execute prepared ESI indexes in the selected training runtime."""
import json
import os
from pathlib import Path

from execution import LocalExecution, resolve_python
from services.common.artifacts import write_json
from .base import TrainingBackend

SOURCE = Path(__file__).resolve().parents[3] / "physical-rsi/ESI"


def _openpi_launch(deployment, config):
    source = Path(config["openpi_source"])
    return {
        "python": deployment["openpi"]["python"],
        "module": "data_processing.training",
        "python_paths": (source / "src", source / "packages/openpi-client/src"),
        "env": {"JAX_PLATFORMS": "cuda", "JAX_PROCESS_COUNT": "1", "JAX_PROCESS_INDEX": "0"},
        "gpus": deployment["gpus"],
    }


def _rlinf_launch(deployment, _config):
    return {
        "python": deployment.get("rlinf_torch", {}).get("python", ".venv-vla/bin/python"),
        "module": "data_processing.training.rlinf",
        "python_paths": (SOURCE.parent / "RPent",),
        "env": {"JAX_PLATFORMS": "cpu"},
        "gpus": deployment["gpus"],
    }


def _openpi_result(result):
    from adapters.esi.data import checkpoint_identity

    return {**checkpoint_identity(SOURCE, result["checkpoint"]), "step": result["step"]}


def _rlinf_result(result):
    keys = ("checkpoint", "checkpoint_sha256", "norm_stats", "config", "embodiment",
            "action_horizon", "action_dim", "step")
    return {key: result[key] for key in keys}


_RUNTIMES = {
    "openpi": (_openpi_launch, _openpi_result),
    "rlinf": (_rlinf_launch, _rlinf_result),
}


class ESITrainingBackend(TrainingBackend):
    def __init__(self, deployment):
        self.deployment = {"gpus": [0], "timeout_sec": 21600, **deployment}

    def execute(self, arguments, output_dir, *, cancel_event=None, on_usage=None):
        from adapters.esi.data import training_config

        runtime = arguments.get("runtime", "openpi")
        try:
            build_launch, read_result = _RUNTIMES[runtime]
        except (KeyError, TypeError):
            raise ValueError(f"Unknown ESI training runtime: {runtime}") from None

        deployment = self.deployment
        execution = LocalExecution(deployment)
        output_dir = Path(output_dir)
        output = output_dir / "training"
        config = training_config(SOURCE, deployment, arguments, output)
        path = output_dir / "config.json"
        write_json(path, config)
        launch = build_launch(deployment, config)
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("TRAIN_") and key != "PHYSICAL_RSI_EXECUTION_RUNTIME"}
        env.update(launch["env"])
        env.update({
            "PYTHONPATH": os.pathsep.join(map(str, (SOURCE, *launch["python_paths"]))),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, launch["gpus"])),
        })
        spec = {"command": [resolve_python(launch["python"], execution), "-u", "-m", launch["module"],
                            "run", "--config", str(path)],
                "cwd": str(SOURCE), "env": env, "process_record": str(output_dir / "process.json")}
        with (output_dir / "stdout.log").open("wb") as stdout, (output_dir / "stderr.log").open("wb") as stderr:
            result = execution.run(spec, {"execution_id": output_dir.name, "output_dir": str(output_dir)},
                                   stdout, stderr, cancel_event=cancel_event)
        if result.cancelled:
            raise InterruptedError("ESI training was cancelled")
        if result.returncode:
            raise RuntimeError(f"ESI trainer exited with {result.returncode}; see {output_dir / 'stderr.log'}")
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
        if result["status"] != "completed" or result["step"] != config["training"]["num_steps"]:
            raise RuntimeError("ESI training did not complete the configured steps")
        return read_result(result)
