"""Robosuite environment integration and tool bindings, loaded independently."""
from importlib import import_module

__all__ = ["RobosuiteWrapper"]


def __getattr__(name):
    if name == "RobosuiteWrapper":
        return import_module(".backend", __name__).RobosuiteWrapper
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
