"""Lazy optional-package compatibility shim helpers for workspace extensions."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType

_PRESERVED_MODULE_ATTRS: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__cached__",
        "__doc__",
        "__file__",
        "__loader__",
        "__name__",
        "__package__",
        "__path__",
        "__spec__",
    }
)


def load_optional_module(target_module: str, *, package: str, purpose: str) -> ModuleType:
    """Import an optional workspace extension module or raise a clear installation error."""
    root_pkg = target_module.split(".", 1)[0]
    try:
        mod = importlib.import_module(target_module)
    except ModuleNotFoundError as exc:
        if exc.name == root_pkg or (exc.name is not None and exc.name.startswith(f"{root_pkg}.")):
            raise ImportError(f"Install '{package}' to {purpose}.") from exc
        raise
    if getattr(mod, "__file__", None) is None:
        sys.modules.pop(target_module, None)
        raise ImportError(f"Install '{package}' to {purpose}.")
    return mod


def install_optional_module_shim(
    shim_name: str,
    target_module: str,
    *,
    package: str,
    purpose: str,
) -> ModuleType:
    """Alias a legacy leaf module directly to its optional workspace package implementation."""
    target = load_optional_module(target_module, package=package, purpose=purpose)
    sys.modules[shim_name] = target
    return target


def install_optional_package_shim(
    shim_name: str,
    target_package: str,
    *,
    package: str,
    purpose: str,
) -> ModuleType:
    """Populate a legacy package namespace from its optional workspace package implementation."""
    target = load_optional_module(target_package, package=package, purpose=purpose)
    shim_mod = sys.modules[shim_name]
    for key, value in target.__dict__.items():
        if key not in _PRESERVED_MODULE_ATTRS:
            shim_mod.__dict__[key] = value
    return target
