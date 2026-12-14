"""Compatibility shim delegating to ``honua_fire_ca_archive.studies``."""

from __future__ import annotations

from honua_fire._compat import install_optional_package_shim

_TARGET = install_optional_package_shim(
    __name__,
    "honua_fire_ca_archive.studies",
    package="honua-fire-ca-archive",
    purpose="use California historical archive studies",
)


def __getattr__(name: str) -> object:
    return getattr(_TARGET, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_TARGET)))
