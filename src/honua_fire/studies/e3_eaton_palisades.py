"""Compatibility shim delegating to ``honua_fire_ca_archive.studies.e3_eaton_palisades``."""

from __future__ import annotations

from honua_fire._compat import install_optional_module_shim

install_optional_module_shim(
    __name__,
    "honua_fire_ca_archive.studies.e3_eaton_palisades",
    package="honua-fire-ca-archive",
    purpose="use California historical archive studies",
)
