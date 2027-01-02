"""Job runners and their Episode tool factories."""
from collections.abc import Callable
from dataclasses import dataclass

from .asp import AsPExecutor
from .base import BaseExecutor
from .cap import CapExecutor


EXECUTOR_ENV = "PHYSICAL_RSI_EXECUTOR"


@dataclass(frozen=True)
class ExecutorRegistration:
    create: type[BaseExecutor]
    tool_factory: str | Callable


EXECUTORS = {
    "cap": ExecutorRegistration(
        create=CapExecutor,
        tool_factory="services.robot_server.executors.cap.tools:prepare_tools",
    ),
    "asp": ExecutorRegistration(
        create=AsPExecutor,
        tool_factory="services.robot_server.executors.asp.tools:prepare_tools",
    ),
}
