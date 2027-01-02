# Physical-RSI-Gym

[简体中文](README_CN.md) · [Project website](https://sail-research-lab.github.io/RSI-Gym/) · [Paper](https://arxiv.org/abs/2612.50975)

Physical-RSI-Gym is an evaluation framework for physical recursive self-improvement (RSI). It runs different methods in shared robot environments and evaluates them under a common protocol. Each method keeps its own learning process and submits candidate policies. The Gym isolates workspaces, schedules jobs, tracks resource use, and evaluates frozen snapshots on held-out seeds.

[Supported methods](#supported-methods) · [Architecture](#architecture) · [Run an experiment](#run-an-experiment) · [Add a method](#add-a-method) · [Add a service](#add-a-service) · [Add a benchmark](#add-a-benchmark)

## Supported methods

The Gym supports **seven methods** through two executors. The Code as Policy executor (`cap`) runs a program submitted by the method. The Agent as Policy executor (`asp`) runs an agent that interacts with the environment.

| Method | Executor | How it improves | Experiment template |
| --- | --- | --- | --- |
| [ASPIRE](adapters/aspire/run.py) | `cap` | Iteratively debugs programs and searches for better variants | [aspire.yaml](configs/aspire.yaml) |
| [HarnessPAI](adapters/harnesspai/run.py) | `cap` | Uses a task graph to generate and refine programs | [harnesspai.yaml](configs/harnesspai.yaml) |
| [RPent](adapters/rpent/run.py) | `asp` | Explores the environment and updates agent memory | [rpent.yaml](configs/rpent.yaml) |
| [EmbodiedEvo](adapters/embodiedevo/run.py) | `asp` | Accumulates experience in the Playground and submits frozen versions for evaluation | [embodiedevo.yaml](configs/embodiedevo.yaml) |
| [ESI](adapters/esi/run.py) | `asp` | Collects trajectories and trains a policy over successive rounds | [esi.yaml](configs/esi.yaml) |
| [Zetta](adapters/zetta/run.py) | `asp` | Searches over policy bundles and evaluates them | [zetta.yaml](configs/zetta.yaml) |
| [ReWeave](adapters/reweave/run.py) | `asp` | Refines context, workflows, and control loops | [reweave.yaml](configs/reweave.yaml) |

The Gym registers [LIBERO-Pro](configs/benchmarks/libero-pro.yaml), [RoboDojo](configs/benchmarks/robodojo.yaml), and [robosuite](configs/benchmarks/robosuite.yaml). The current launcher accepts `libero-pro`, `robodojo`, or `all`. The `all` option starts LIBERO-Pro and RoboDojo only. Each method must support the observation, action, and tool interfaces of the selected environment.

## Architecture

```mermaid
flowchart TD
    Run["run.bash → main.py"] --> Adapter["MethodAdapter · Native method and workspace"]
    Adapter -->|Training job| Robot["Robot Server"]
    Adapter -->|Publish candidate| Eval["evaluation.py · Frozen snapshot"]
    Eval -->|Evaluation job| Robot
    Robot --> Jobs["JobManager · Scheduler · Budget checks"]
    Jobs --> Runner["RobotJobRunner"]
    Runner --> Executor["Executor · cap / asp"]
    Executor --> Episode["Episode · Interaction and step counting"]
    Episode --> Backend["BenchmarkWrapper · Simulation and success checks"]
    Adapter --> LLM["LLM Server · Model routing and usage tracking"]
    Adapter -->|ESI training| Train["Train Server · Training and weight transfer"]
    Adapter --> Provider["Provider · Perception, planning, and VLA inference"]
    Executor -->|Tool calls| Provider
```

Training and evaluation use the same robot execution path. Each method learns in an isolated `workspace/`. When the method publishes a candidate, [evaluation.py](evaluation.py) snapshots the workspace and configuration, then runs the candidate on held-out `eval` seeds. Training can continue in the workspace without changing earlier snapshots.

| Component | Responsibilities |
| --- | --- |
| [main.py](main.py) · [Experiment management](services/common/experiment.py) | Select the method, assign experiment IDs, manage workspaces, resume runs, and archive results |
| [Adapters](adapters/) · [Native methods](physical-rsi/) | Coordinate each method's workflow, translate native interfaces in `compat/`, and share execution utilities through `runtime/` |
| [Execution](execution/) | Run methods and simulators locally or in Harbor containers |
| [Clients](clients/) · [Tooling](services/tooling/) | Connect to services and assemble tools for each executor and benchmark |
| [JobManager](services/common/manager.py) · [Scheduler](services/common/scheduler.py) · [Budget](services/common/budget.py) | Manage jobs, allocate GPUs and workers, track usage, and enforce budgets |
| [RobotJobRunner](services/robot_server/job.py) · [Episode](services/robot_server/run.py) · [Backends](services/robot_server/backends/) | Invoke executors, manage individual episodes, and map the shared interface to each simulator |

## Run an experiment

### Install dependencies

Run the following commands from the repository root on Linux or WSL2. The launch scripts use the `physical_rsi_gym` Conda environment. Activate it and install the [platform dependencies](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

Choose the dependencies for your [method](requirements/method/), [simulator](requirements/benchmark/), and [vision-language-action (VLA) model](requirements/vla/). For example, to run ASPIRE locally with LIBERO-Pro, first prepare compatible versions of PyTorch and CUDA, along with the required source code and assets under `third_party/`. Then run the following command in the ASPIRE environment. The LIBERO-Pro requirements already include robosuite.

```bash
python -m pip install -r requirements/method/requirements-aspire.txt -r requirements/benchmark/requirements-libero-pro.txt
```

The ASPIRE template defaults to Harbor. Pass `--execution local` to `run.bash` for local execution.

If you use the Harbor sandbox, create a separate launcher environment on the host. Its Python executable must match `sandbox.runner_python` in [configs/services.yaml](configs/services.yaml).

```bash
python -m venv .venv-harbor
.venv-harbor/bin/python -m pip install -r requirements/harbor.txt
```

### Configure the experiment

| Setting | Configuration |
| --- | --- |
| Method, model, tasks, and evaluation | `method`, `llm`, `tasks`, and `evaluation` in `configs/<method>.yaml` |
| Training, validation, and evaluation seeds | `tasks` in `configs/benchmarks/<benchmark>.yaml` |
| Service endpoints and resource allocation | `robot`, `llm`, `provider`, `train`, `sandbox`, and `budget` in [configs/services.yaml](configs/services.yaml) |

Set the Python interpreter paths, GPU assignments, and model checkpoint paths for your machine. For a local configuration, copy `configs/services.yaml` to `configs/services.local.yaml`, which Git ignores. Pass `--services-config configs/services.local.yaml` to both launch scripts. If the sandbox needs a separate LLM gateway, set `llm.sandbox_url` in that file.

In the terminal where you start the shared services, export the environment variable for the model you plan to use.

| Model | API key environment variable | Service URL |
| --- | --- | --- |
| DeepSeek | `ANTHROPIC_API_KEY` | Configured by default |
| GPT | `OPENAI_API_KEY` | Set `base_url` in your local configuration |
| Claude | `CLAUDE_API_KEY` | Set `base_url` in your local configuration |

The launch scripts do not load `.env` automatically. Keep API keys out of shell scripts and YAML files.

### Run ReWeave on LIBERO-Pro

The single-task template [configs/reweave.yaml](configs/reweave.yaml) runs [ReWeave](physical-rsi/ReWeave/pyproject.toml) with the Python interpreter at `.venv-reweave/bin/python`. Check the interpreter and checkpoint paths for the `sam3` and `pi05_libero_rlinf` providers in [configs/services.yaml](configs/services.yaml).

The default budgets for cumulative token usage and physical interaction steps are both `-1`, which means **unlimited**. To cap usage, set `budget.tokens` and `budget.physical_steps` before starting the services.

In the first terminal, start the shared services with [services.bash](services.bash). Keep the terminal open and wait for the `[startup]` message confirming that the services are ready.

```bash
bash services.bash --method reweave --benchmark libero-pro
```

In a second terminal, launch the experiment with [run.bash](run.bash).

```bash
bash run.bash --method reweave --no-panel --output-dir runs/reweave-libero
```

For a single-task run, `tasks.benchmark` selects the environment and each task name follows the `suite/task_name` format. To resume a run, pass `--resume-dir` to `run.bash`. For cross-task transfer, use `bash run.bash --transfer`, which calls [run_transfer.py](run_transfer.py).

### Inspect results

The example writes its outputs to `runs/reweave-libero/`.

| File or directory | Contents |
| --- | --- |
| `result.json` | Experiment results |
| `experiment.json` | Experiment configuration |
| `attempts/` | Logs for each execution attempt |
| `candidates/` | Frozen candidate snapshots |
| `evaluation/` | Evaluation artifacts |

## Add a method

Choose an adapter based on what the method submits to the Gym.

| Policy type | Base class | Training and publication | Examples |
| --- | --- | --- | --- |
| Executable program | [CodeAsPolicyAdapter](adapters/cap/run.py) | `submit_program()`, `publish_program()` | [ASPIRE](adapters/aspire/) |
| Interactive agent | [AgentAsPolicyAdapter](adapters/asp/run.py) | `run_agent()`, `propose()` | [RPent](adapters/rpent/), [ReWeave](adapters/reweave/) |

1. **Add the source and configuration.** Place the native source under `physical-rsi/<Method>/`. Copy a template from a similar method to `configs/<method>.yaml`. Set `method.name`, the source path, the Python interpreter, and one existing task.
2. **Implement the adapter.** In `adapters/<method>/run.py`, implement the [MethodAdapter](adapters/base.py) hooks. In `prepare()`, first call `super().prepare(config, prepared)` to resolve the model and tasks, then prepare the workspace. Use `execute()` to run the native workflow and publish candidates. Override `evaluation()` and `_finalize()` as needed.
3. **Connect the native interfaces.** For an agent policy, register `adapters.<method>.native` in [NATIVE_MODULES](adapters/asp/run.py). Read the JSON file specified by `--request` and write the result to `result_path`. Use [EnvRPC](adapters/asp/env.py) to request a training job or attach to an evaluation job. Keep method-specific field conversions in `compat/`.
4. **Register and test the method.** Add the adapter to `METHODS` in [main.py](main.py) and declare the method and its service dependencies in [services.bash](services.bash). For transfer experiments, also update `METHODS` in [run_transfer.py](run_transfer.py). Start with one task, publish a candidate, and confirm that the Gym can evaluate its frozen snapshot independently.

## Add a service

The Gym uses providers for perception, planning, and VLA inference. To connect an existing service, configure its endpoint and client. If the Gym also needs to launch the service, add a startup command and a readiness check.

1. **Define the interface.** Specify the request, response, and health check. Put shared service entry points in `services/tooling/` and reusable clients in `clients/`. See the [Pi0.5 service](services/tooling/pi05.py) and [action client](clients/pi05.py).
2. **Configure deployment.** Set `provider.<name>.url` in [configs/services.yaml](configs/services.yaml). For locally launched services, also specify `python`, `gpu`, and the required assets. If [build_services()](services/tooling/providers.py) constructs the client, call `register_provider()` in the same module to register the provider name.
3. **Update the launcher.** In [services.bash](services.bash), add the service to `names` for each method that needs it. Update `asset_fields`, add the startup command, and call `wait_ready`.

For example, RPent, Zetta, and ReWeave share `pi05_libero_rlinf`. The provider returns actions and inference metadata. Each method selects the fields its native interface expects. Adapters read service addresses from `config["provider"][name]["url"]`.

To add an upstream LLM route, configure `llm.models`. For training jobs and model weight transfers, see the [Train Server](services/train_server/) and [ESI adapter](adapters/esi/run.py).

## Add a benchmark

A benchmark defines the native environment, layouts, observations, actions, and success criteria. See the [LIBERO-Pro](services/robot_server/backends/libero/backend.py) and [RoboDojo](services/robot_server/backends/robodojo/backend.py) backends.

1. **Implement the environment wrapper.** Subclass [BenchmarkWrapper](services/robot_server/backends/base.py) in `services/robot_server/backends/<name>/backend.py`. Implement `get_task()`, `create_environment()`, and `observe()`. Override `reset()`, `step()`, `check_success()`, and `feedback()` as needed. Declare sensor fields and action semantics with [ObservationSpec and ActionSpec](services/robot_server/type.py).
2. **Register the benchmark and its tools.** Call `register_benchmark()` in [backends/__init__.py](services/robot_server/backends/__init__.py). Add benchmark-specific tools to the backend's `tools.py` and bind them to executors with `BenchmarkBinding`. The [tool catalog](services/tooling/catalog.py) reads these bindings.
3. **Configure tasks and resources.** For each `suite/task_name`, set `train`, `validation`, and `eval` in `configs/benchmarks/<name>.yaml`. Set the interpreter, GPU assignments, worker count, and environment variables under `robot.benchmarks.<name>` in `configs/services.yaml`.
4. **Expose the benchmark in the launcher.** Update the `--benchmark` options in the [Robot Server](services/robot_server/main.py) and [services.bash](services.bash). Include the benchmark in `all` and in transfer groups where appropriate. Query a registered task, then verify reset behavior, step counting, and success detection in one episode.

The RoboDojo registration below points to the wrapper class exported by the backend package. Each executor has its own tool binding.

```python
register_benchmark("robodojo", "robodojo:RoboDojoWrapper", bindings={
    "cap": BenchmarkBinding(configure="services.robot_server.backends.robodojo.tools:cap"),
    "asp": BenchmarkBinding(configure="services.robot_server.backends.robodojo.tools:asp"),
})
```

Once the Robot Server is running with RoboDojo enabled, use the registered names to query a task.

```bash
python -m clients.platform task --benchmark robodojo --suite generalization --task-name stack_blocks
```
