# Physical-RSI-Gym

Physical-RSI-Gym 用统一的机器人环境和评测流程运行不同的自进化方法。原生方法负责学习并提交候选策略，Gym 负责工作区隔离、作业调度、资源计量和冻结评测。

[项目主页](https://sail-research-lab.github.io/RSI-Gym/) · [论文](https://arxiv.org/abs/2612.50975) · [Gym 架构](#gym-架构) · [运行实验](#运行实验) · [接入新方法](#接入新方法) · [接入新服务](#接入新服务) · [接入新 Benchmark](#接入新-benchmark)

## 已接入的方法

当前接入 **7 个方法**，共用两类执行器。CaP（Code as Policy）执行方法提交的程序，AsP（Agent as Policy）运行 Agent 并与环境交互。

| 方法 | 执行器 | 主要能力 | 实验模板 |
| --- | --- | --- | --- |
| [ASPIRE](adapters/aspire/run.py) | `cap` | 程序迭代调试与进化搜索 | [aspire.yaml](configs/aspire.yaml) |
| [HarnessPAI](adapters/harnesspai/run.py) | `cap` | 基于任务图生成和改进程序 | [harnesspai.yaml](configs/harnesspai.yaml) |
| [RPent](adapters/rpent/run.py) | `asp` | Agent 探索与记忆更新 | [rpent.yaml](configs/rpent.yaml) |
| [EmbodiedEvo](adapters/embodiedevo/run.py) | `asp` | 在 Playground 中积累经验并冻结评测 | [embodiedevo.yaml](configs/embodiedevo.yaml) |
| [ESI](adapters/esi/run.py) | `asp` | 采集轨迹并逐轮训练策略 | [esi.yaml](configs/esi.yaml) |
| [Zetta](adapters/zetta/run.py) | `asp` | 搜索和评测策略包 | [zetta.yaml](configs/zetta.yaml) |
| [ReWeave](adapters/reweave/run.py) | `asp` | 进化上下文、工作流和控制循环 | [reweave.yaml](configs/reweave.yaml) |

平台已注册 [LIBERO-Pro](configs/benchmarks/libero-pro.yaml)、[RoboDojo](configs/benchmarks/robodojo.yaml) 和 [robosuite](configs/benchmarks/robosuite.yaml)。当前启动脚本可选 `libero-pro`、`robodojo` 或 `all`（前两者）。具体方法还需支持所选环境的观测、动作和工具接口。

## Gym 架构

```mermaid
flowchart TD
    Run["run.bash → main.py"] --> Adapter["MethodAdapter · 原生方法与工作区"]
    Adapter -->|训练作业| Robot["Robot Server"]
    Adapter -->|发布候选| Eval["evaluation.py · 冻结快照"]
    Eval -->|评测作业| Robot
    Robot --> Jobs["JobManager · Scheduler · 预算检查"]
    Jobs --> Runner["RobotJobRunner"]
    Runner --> Executor["Executor · cap / asp"]
    Executor --> Episode["Episode · 交互与计步"]
    Episode --> Backend["BenchmarkWrapper · 仿真与成功判定"]
    Adapter --> LLM["LLM Server · 模型路由与计量"]
    Adapter -->|ESI 训练| Train["Train Server · 训练与权重交接"]
    Adapter --> Provider["Provider · 感知、规划、VLA"]
    Executor -->|工具调用| Provider
```

训练和评测共用机器人执行链路。方法在独立的 `workspace/` 中学习，发布候选后，[evaluation.py](evaluation.py) 保存工作区和配置快照，在预留的 `eval` 种子上执行。后续训练可以继续更新工作区，已发布的快照保持不变。

| 模块 | 职责 |
| --- | --- |
| [main.py](main.py) · [实验管理](services/common/experiment.py) | 选择方法，管理实验身份、工作区、断点恢复和结果归档 |
| [adapters/](adapters/) · [原生源码](physical-rsi/) | Adapter 组织方法流程，`compat/` 转换原生接口，`runtime/` 提供共享运行支持 |
| [execution/](execution/) | 按配置在本机或 Harbor 容器中运行方法和仿真进程 |
| [clients/](clients/) · [services/tooling/](services/tooling/) | 客户端访问服务，工具层按执行器和 Benchmark 组装环境工具 |
| [JobManager](services/common/manager.py) · [Scheduler](services/common/scheduler.py) · [Budget](services/common/budget.py) | 管理作业、分配 GPU 与 worker、记录用量并检查预算 |
| [RobotJobRunner](services/robot_server/job.py) · [Episode](services/robot_server/run.py) · [Backends](services/robot_server/backends/) | 调用执行器，管理单局交互，将统一接口映射到具体仿真环境 |

## 运行实验

在 Linux / WSL2 的仓库根目录运行。启动脚本使用 `physical_rsi_gym` Conda 环境。激活该环境后，先安装[平台依赖](requirements.txt)。

```bash
python -m pip install -r requirements.txt
```

根据实验选择 [方法](requirements/method/)、[仿真环境](requirements/benchmark/) 和 [VLA 推理](requirements/vla/) 的依赖。以本地 ASPIRE + LIBERO-PRO 为例，先准备与机器匹配的 Torch、CUDA 和所需的 `third_party/` 源码及资产，再在对应环境中运行以下命令。LIBERO-PRO 的清单已包含 robosuite 依赖。

```bash
python -m pip install -r requirements/method/requirements-aspire.txt -r requirements/benchmark/requirements-libero-pro.txt
```

使用 Harbor 沙箱时，在宿主机上单独准备启动环境，路径与 [configs/services.yaml](configs/services.yaml) 中的 `sandbox.runner_python` 一致。

```bash
python -m venv .venv-harbor
.venv-harbor/bin/python -m pip install -r requirements/harbor.txt
```

按机器环境配置解释器、GPU、权重路径和模型凭据环境变量。

在启动共享服务的终端中设置所选模型的密钥环境变量。DeepSeek 使用 `ANTHROPIC_API_KEY`，GPT 使用 `OPENAI_API_KEY`，Claude 使用 `CLAUDE_API_KEY`。GPT 和 Claude 的 `base_url` 默认留空，使用前请在本机配置中填写对应服务地址。脚本不会自动加载 `.env`，请勿将密钥写入脚本或 YAML。

可将 `configs/services.yaml` 复制为 Git 已忽略的 `configs/services.local.yaml`，在两个终端都使用 `--services-config configs/services.local.yaml`。需要单独的沙箱网关地址时，在本机配置 `llm.sandbox_url`。

| 要决定的内容 | 配置位置 |
| --- | --- |
| 运行哪个方法、模型和任务 | `configs/<method>.yaml` 中的 `method`、`llm`、`tasks`、`evaluation` |
| 任务有哪些训练、验证和评测种子 | `configs/benchmarks/<benchmark>.yaml` 中的 `tasks` |
| 服务在哪里运行、分配多少资源 | [configs/services.yaml](configs/services.yaml) 中的 `robot`、`llm`、`provider`、`train`、`sandbox` 和 `budget` |

以 ReWeave 在 LIBERO-Pro 上的单任务实验为例。**默认累计 token 和物理步数预算为 `-1`，表示不限额。** 实际运行前可设置 `budget.tokens` 和 `budget.physical_steps`。

```bash
# 终端 1，等待提示“公共服务已就绪”
bash services.bash --method reweave --benchmark libero-pro

# 终端 2，默认读取 configs/reweave.yaml
bash run.bash --method reweave --no-panel --output-dir runs/reweave-libero
```

[services.bash](services.bash) 启动并管理共享服务。[run.bash](run.bash) 启动实验，单任务的环境由 `tasks.benchmark` 指定，任务名采用 `suite/task_name`。使用自定义部署时，两个终端传入相同的 `--services-config`。

结果见输出目录的 `result.json`。`experiment.json` 记录实验配置，`attempts/` 保存每次执行的日志，`candidates/` 保存候选快照，`evaluation/` 保存评测产物。续跑使用 `--resume-dir`，跨任务实验使用 [run_transfer.py](run_transfer.py) 对应的 `bash run.bash --transfer` 入口。

## 接入新方法

先确定方法交给 Gym 执行的内容，再选用对应的 Adapter。

| 策略形式 | 继承 | 训练与发布 | 示例 |
| --- | --- | --- | --- |
| 可执行程序 | [CodeAsPolicyAdapter](adapters/cap/run.py) | `submit_program()`、`publish_program()` | [ASPIRE](adapters/aspire/) |
| 交互式 Agent | [AgentAsPolicyAdapter](adapters/asp/run.py) | `run_agent()`、`propose()` | [RPent](adapters/rpent/)、[ReWeave](adapters/reweave/) |

1. **放置源码和配置。** 原生源码放入 `physical-rsi/<Method>/`。复制同类方法的模板到 `configs/<method>.yaml`，设置 `method.name`、源码路径、解释器和一个已有任务。
2. **实现方法入口。** 在 `adapters/<method>/run.py` 实现 [MethodAdapter](adapters/base.py) 的钩子。`prepare()` 先调用 `super().prepare(config, prepared)` 解析模型和任务，再准备工作区。`execute()` 运行原生流程并发布候选。按需覆盖 `evaluation()` 和 `_finalize()`。
3. **桥接原生接口。** AsP 方法在 [NATIVE_MODULES](adapters/asp/run.py) 登记 `adapters.<method>.native`。入口读取 `--request` 指向的 JSON，将结果写入 `result_path`。复用 [EnvRPC](adapters/asp/env.py) 申请训练作业或绑定评测作业，原生字段转换放入方法的 `compat/`。
4. **注册并联调。** 在 [main.py](main.py) 的 `METHODS` 登记 Adapter，在 [services.bash](services.bash) 加入方法名和服务依赖。需要迁移实验时，再更新 [run_transfer.py](run_transfer.py) 的 `METHODS`。先用一个任务发布初版，确认 Gym 能从冻结快照独立评测。

## 接入新服务

感知、规划和 VLA 服务按 Provider 接入。已有服务只需配置地址和客户端。需要由 Gym 拉起的新服务，再补充启动与就绪检查。

1. **定义服务接口。** 约定请求、响应和健康检查。公共服务入口可放在 `services/tooling/`，可复用的客户端放在 `clients/`。参考 [Pi0.5 服务](services/tooling/pi05.py) 和 [动作客户端](clients/pi05.py)。
2. **声明部署参数。** 在 [configs/services.yaml](configs/services.yaml) 的 `provider.<name>` 下填写 `url`，本机启动还需指定 `python`、`gpu` 和所需资产。通过 [build_services()](services/tooling/providers.py) 构造客户端时，在同一模块用 `register_provider()` 登记名称。
3. **接入启动脚本。** 在 [services.bash](services.bash) 的 `names` 中声明哪些方法需要该服务，补齐 `asset_fields`、启动命令和 `wait_ready`。Adapter 从解析后的 `config["provider"][name]["url"]` 获取地址。

例如 `pi05_libero_rlinf` 由 RPent、Zetta 和 ReWeave 共用。Provider 返回动作和推理元数据，各方法按原生接口选择字段。新增上游 LLM 路由可直接配置 `llm.models`。需要管理训练作业和交接权重时，可参考 [Train Server](services/train_server/) 与 [ESI](adapters/esi/run.py)。

## 接入新 Benchmark

Benchmark 负责原生环境、布局、观测、动作和成功判定。参考 [LIBERO-Pro](services/robot_server/backends/libero/backend.py) 或 [RoboDojo](services/robot_server/backends/robodojo/backend.py)。

1. **实现环境封装。** 在 `services/robot_server/backends/<name>/backend.py` 继承 [BenchmarkWrapper](services/robot_server/backends/base.py)。实现 `get_task()`、`create_environment()` 和 `observe()`，按环境需要覆盖 `reset()`、`step()`、`check_success()` 和 `feedback()`。通过 [ObservationSpec 和 ActionSpec](services/robot_server/type.py) 声明传感器字段和控制语义。
2. **注册环境与工具。** 在 [backends/__init__.py](services/robot_server/backends/__init__.py) 调用 `register_benchmark()`。专属工具放在后端的 `tools.py`，用 `BenchmarkBinding` 绑定执行器。[工具组装代码](services/tooling/catalog.py) 会读取这些绑定。
3. **配置任务与资源。** 在 `configs/benchmarks/<name>.yaml` 为每个 `suite/task_name` 配置 `train`、`validation`、`eval`。在 `configs/services.yaml` 的 `robot.benchmarks.<name>` 中指定解释器、GPU、worker 数和环境变量。
4. **开放启动入口。** 同步更新 [Robot Server](services/robot_server/main.py) 和 [services.bash](services.bash) 的 `--benchmark` 选项，按需加入 `all` 和迁移分组。先查询一个已注册任务，再检查单局重置、动作计步和成功判定。

以已有的 RoboDojo 注册为例，`wrapper` 指向后端包导出的类，两个执行器分别声明工具绑定。

```python
register_benchmark("robodojo", "robodojo:RoboDojoWrapper", bindings={
    "cap": BenchmarkBinding(configure="services.robot_server.backends.robodojo.tools:cap"),
    "asp": BenchmarkBinding(configure="services.robot_server.backends.robodojo.tools:asp"),
})
```

启动对应的 Robot Server 后，可用同一组名称查询任务。

```bash
python -m clients.platform task --benchmark robodojo --suite generalization --task-name stack_blocks
```
