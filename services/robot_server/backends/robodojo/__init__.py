"""RoboDojo environment integration and tool bindings, loaded independently."""
from importlib import import_module

__all__ = ["RoboDojoWrapper"]


def __getattr__(name):
    if name == "RoboDojoWrapper":
        return import_module(".backend", __name__).RoboDojoWrapper
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
