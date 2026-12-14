"""Compatibility shim delegating to ``honua_fire_ca_archive.studies.e4_prefire_gap``."""

from __future__ import annotations

from honua_fire._compat import install_optional_module_shim

install_optional_module_shim(
    __name__,
    "honua_fire_ca_archive.studies.e4_prefire_gap",
    package="honua-fire-ca-archive",
    purpose="use California historical archive studies",
)
