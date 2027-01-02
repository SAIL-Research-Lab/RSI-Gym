"""Method-specific preparation, execution, candidate description and native artifacts."""
from abc import ABC, abstractmethod

from services.common import components


class MethodAdapter(ABC):
    freezing_file = None
    finalize_before_cleanup = False
    platform_prompt = (
        "You are running in Physical-RSI-Gym. Use the platform MCP for task/resource queries, "
        "job status/cancellation; its schemas describe parameters. "
        "Keep the native method's learning workflow, but follow this run's task/seed assignments, "
        "entry points and limits over native examples. Environments, model services and GPU scheduling "
        "are ready: skip installation and service startup; use the supplied execution tools. "
        "The platform owns final evaluation; do not tune on its held-out results. "
        "Task success is distinct from episode termination. Keep collision checks and execution/success thresholds unchanged."
        "\n\nRead each required instruction file completely before proceeding. "
        "Read long files in consecutive chunks of at most 150 lines, returning each chunk in a separate tool response. "
        "Do not combine multiple long files into a single tool response. "
        "If output is truncated, retrieve all omitted sections in smaller chunks before continuing."
    )
    training_prompt = (
        "For training episodes, execution_ok reports whether the policy ran successfully. "
        "task_success reports whether the environment goal was met. "
        "feedback.json lists available artifacts relative to the run directory. "
        "Job-relative paths from platform.status can be used with platform.read."
    )

    def prepare(self, config, prepared) -> None:
        """Update prepared in place for execute(); the launcher ignores the return value.

        Load frozen resources and resolve configured LLM and task assignments.
        The launcher adds evaluation_url after preparation.
        """
        frozen = components.load(self.freezing_file, config.get("training", {}))
        prepared.update(inherit_from=config.get("inherit_from"),
                        frozen_components=list(frozen), frozen_resources=frozen)
        prepared["initial_config"] = {**prepared["initial_config"], "frozen_resources": frozen}
        prepared["experiment_record"]["frozen_components"] = list(frozen)
        if llm := config.get("llm"):
            from clients.llm import LLMClient

            model = LLMClient(llm["base_url"], llm["model"]).describe(expected_protocol=llm.get("protocol"))
            prepared["initial_config"]["llm"] = {**llm, "protocol": model["protocol"]}
        if tasks := config.get("tasks"):
            from clients.tasks import TaskClient

            prepared["tasks"] = TaskClient(config["services"]["robot"]).resolve(tasks)

    @staticmethod
    def _task_seeds(prepared):
        """Read the seed partitions already loaded by the platform."""
        return prepared["initial_config"]["tasks"]["seeds"]

    @abstractmethod
    def execute(self, prepared):
        """Run the native workflow and return its result fields."""

    def evaluation(self, candidate, execution_request, prepared):
        """Describe method-specific candidate identity and execution options."""
        return candidate, execution_request

    def _finalize(self, prepared, result):
        """Collect native artifacts and finalize the method's execution records."""
