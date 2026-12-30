"""Build reports, derived geometry artifacts and headless views."""

from typing import Any

__all__ = ["BuildOptions", "build_model"]


def __getattr__(name: str) -> Any:
    if name in ("BuildOptions", "build_model"):
        from . import sandbox

        return getattr(sandbox, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
