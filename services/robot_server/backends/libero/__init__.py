"""LIBERO environment integration and tool bindings, loaded independently."""
from importlib import import_module

__all__ = ["LiberoProWrapper"]


def __getattr__(name):
    if name == "LiberoProWrapper":
        return import_module(".backend", __name__).LiberoProWrapper
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
