"""Parity test verifying honua_fire.interfaces.honua_gp matches honua-nvidia-packs contract."""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from honua_fire.interfaces import honua_gp as fire_gp

REPO_ROOT = Path(__file__).resolve().parents[1]
NVIDIA_PACKS_CONTRACT = REPO_ROOT.parent / "honua-nvidia-packs" / "packs" / "common" / "contract.py"


def _load_nvidia_packs_contract() -> Any:
    if not NVIDIA_PACKS_CONTRACT.is_file():
        pytest.skip("Sibling honua-nvidia-packs repository not present in isolated snapshot.")
    mod_name = "_honua_nvidia_packs_contract_readonly_probe"
    spec = importlib.util.spec_from_file_location(mod_name, NVIDIA_PACKS_CONTRACT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop(mod_name, None)


def test_real_gp_result_contract_parity_with_honua_nvidia_packs(tmp_path: Path) -> None:
    """Verify honua_fire.interfaces.honua_gp.GpResult and sibling GP types match honua-nvidia-packs."""
    packs_contract = _load_nvidia_packs_contract()

    # 1. Constants & GpStatus enum values.
    assert fire_gp.BROKER_MAX_TOTAL_BYTES == packs_contract.BROKER_MAX_TOTAL_BYTES
    assert fire_gp.GpStatus.SUCCEEDED == packs_contract.GpStatus.SUCCEEDED
    assert fire_gp.GpStatus.FAILED == packs_contract.GpStatus.FAILED

    # 2. GpResult dataclass field & behavioral parity.
    fire_fields = [(f.name, f.default) for f in dataclasses.fields(fire_gp.GpResult)]
    pack_fields = [(f.name, f.default) for f in dataclasses.fields(packs_contract.GpResult)]
    assert fire_fields == pack_fields

    for cls in (fire_gp.GpResult, packs_contract.GpResult):
        ok_res = cls.succeeded("ok")
        assert ok_res.status == "succeeded" and ok_res.message == "ok" and ok_res.ok is True
        fail_res = cls.failed("boom")
        assert fail_res.status == "failed" and fail_res.message == "boom" and fail_res.ok is False
        with pytest.raises(ValueError):
            cls.failed("")
        with pytest.raises(dataclasses.FrozenInstanceError):
            ok_res.status = "failed"  # type: ignore[misc]

    # 3. Artifact, CheckpointRecord, and GpContext field parity.
    for name in ("Artifact", "CheckpointRecord", "GpContext"):
        f_names = [f.name for f in dataclasses.fields(getattr(fire_gp, name))]
        p_names = [f.name for f in dataclasses.fields(getattr(packs_contract, name))]
        assert f_names == p_names, f"{name} dataclass fields diverged: {f_names} vs {p_names}"

    # 4. OutputSink and CancellationToken behavioral parity.
    sample = tmp_path / "summary.json"
    sample.write_text('{"ok": true}', encoding="utf-8")
    for sink_cls, err_cls in (
        (fire_gp.OutputSink, fire_gp.OutputSizeExceeded),
        (packs_contract.OutputSink, packs_contract.OutputSizeExceeded),
    ):
        sink = sink_cls(max_total_bytes=64)
        art = sink.add_artifact("summary.json", sample)
        assert art.name == "summary.json" and sink.total_bytes == sample.stat().st_size
        with pytest.raises(ValueError):
            sink.add_artifact("summary.json", sample)
        with pytest.raises(ValueError):
            sink.add_artifact("../escape.json", sample)
        tiny = sink_cls(max_total_bytes=4)
        with pytest.raises(err_cls):
            tiny.add_artifact("summary.json", sample)

    for tok_cls, cancel_err in (
        (fire_gp.CancellationToken, fire_gp.JobCancelled),
        (packs_contract.CancellationToken, packs_contract.JobCancelled),
    ):
        tok = tok_cls()
        assert tok.is_cancelled is False
        tok.raise_if_cancelled()
        tok.cancel()
        assert tok.is_cancelled is True
        with pytest.raises(cancel_err):
            tok.raise_if_cancelled()
