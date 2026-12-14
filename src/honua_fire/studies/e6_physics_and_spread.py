"""Compatibility shim delegating to ``honua_fire_ca_archive.studies.e6_physics_and_spread``."""

from __future__ import annotations

from honua_fire._compat import install_optional_module_shim

install_optional_module_shim(
    __name__,
    "honua_fire_ca_archive.studies.e6_physics_and_spread",
    package="honua-fire-ca-archive",
    purpose="use California historical archive studies",
)
