"""Compatibility shim delegating to ``honua_fire_evals``."""

from __future__ import annotations

from honua_fire._compat import install_optional_package_shim

_TARGET = install_optional_package_shim(
    __name__,
    "honua_fire_evals",
    package="honua-fire-evals",
    purpose="run agent evaluations",
)


def __getattr__(name: str) -> object:
    return getattr(_TARGET, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_TARGET)))
