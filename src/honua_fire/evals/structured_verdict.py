"""Compatibility shim delegating to ``honua_fire_evals.structured_verdict``."""

from __future__ import annotations

from honua_fire._compat import install_optional_module_shim

install_optional_module_shim(
    __name__,
    "honua_fire_evals.structured_verdict",
    package="honua-fire-evals",
    purpose="run agent evaluations",
)
