"""Backend discovery without loading native libraries."""

import importlib
from collections.abc import Callable

from .protocol import Kernel

BUILTIN_KERNELS: dict[str, tuple[str, str]] = {
    "occt": ("cad.kernel.occt", "OcctKernel"),
    "manifold": ("cad.kernel.manifold", "ManifoldKernel"),
    "smlib": ("cad.kernel.adapters", "SmlibKernel"),
    "rust_brep": ("cad.kernel.adapters", "RustBrepKernel"),
}
_factories: dict[str, Callable[[], Kernel]] = {}


def register_kernel(name: str, factory: Callable[[], Kernel]) -> None:
    """Register a factory, overriding any existing entry for this name."""
    _factories[name] = factory


def list_kernels() -> list[str]:
    return sorted(BUILTIN_KERNELS.keys() | _factories.keys())


def get_kernel(name: str = "occt") -> Kernel:
    """Create a fresh kernel for one build."""
    if name in _factories:
        return _factories[name]()
    module, cls = BUILTIN_KERNELS[name]
    return getattr(importlib.import_module(module), cls)()
