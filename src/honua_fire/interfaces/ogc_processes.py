"""OGC API - Processes Part 1 (Core) descriptors and execution handlers for honua-fire.

Exposes five standard OGC processes ready for Honua Server and ``@honua/sdk-js``:
- ``honua-fire-discover``
- ``honua-fire-run``
- ``honua-fire-verify``
- ``honua-fire-replay``
- ``honua-fire-compare``

Every handler delegates directly to the shared core execution engine and returns
exact core ``claim_text``, ``claim_id``, ``claim_state``, ``limitations``,
``evidence_level``, ``evidence_id``, ``checks_not_run``, and ``failure_state``
UNCHANGED alongside an ``application/geo+json`` ``map_summary.geojson`` output.
"""

from __future__ import annotations

import json
import tempfile
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from honua_fire.interfaces.honua_gp import create_local_context, execute

OGC_CONFORMANCE_CLASSES: tuple[str, ...] = (
    "http://www.opengis.net/spec/ogcapi-processes-1/1.0/conf/core",
    "http://www.opengis.net/spec/ogcapi-processes-1/1.0/conf/json",
    "http://www.opengis.net/spec/ogcapi-processes-1/1.0/conf/oas30",
    "http://www.opengis.net/spec/ogcapi-processes-1/1.0/conf/job-list",
)

_COMMON_OUTPUTS: dict[str, Any] = {
    "result": {
        "title": "Structured Honua Fire Evaluation Result",
        "description": (
            "Verbatim core claim_id, claim_state, claim_text, evidence_level (L1-L5), "
            "evidence_id, limitations, checks_not_run, and failure_state."
        ),
        "schema": {
            "type": "object",
            "contentMediaType": "application/json",
        },
    },
    "map_summary": {
        "title": "Map Summary GeoJSON",
        "description": (
            "RFC 7946 FeatureCollection carrying claim, evidence level, limitations, "
            "and prospective experimental banner for Honua Server and @honua/sdk-js."
        ),
        "schema": {
            "type": "object",
            "contentMediaType": "application/geo+json",
        },
    },
    "trace": {
        "title": "Honua GP Provenance Trace",
        "description": "Step-by-step DAG execution trace conforming to honua.gp.trace.v1.",
        "schema": {
            "type": "object",
            "contentMediaType": "application/json",
        },
    },
}

_PROCESS_DESCRIPTORS: dict[str, dict[str, Any]] = {
    "honua-fire-discover": {
        "id": "honua-fire-discover",
        "version": "1.0.0",
        "title": "Honua Fire Regional Data Discovery",
        "description": (
            "Discover regional wildfire catalog eligibility (HRRR/GFS, LANDFIRE, Sentinel-2, "
            "RAWS, DINS), validate optional local GeoJSON/GeoParquet overlays, and surface "
            "missing truth labels or regional fallbacks without live scraping."
        ),
        "jobControlOptions": ["sync-execute", "async-execute"],
        "outputTransmission": ["value", "reference"],
        "keywords": ["wildfire", "discovery", "stac", "ogc-processes", "honua-fire"],
        "inputs": {
            "bbox_wgs84": {
                "title": "AOI Bounding Box (WGS84)",
                "minOccurs": 1,
                "maxOccurs": 1,
                "schema": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
            },
            "as_of_time": {
                "title": "As-Of Timestamp (UTC ISO-8601)",
                "minOccurs": 1,
                "maxOccurs": 1,
                "schema": {"type": "string", "format": "date-time"},
            },
            "task": {
                "title": "Wildfire Evaluation Task",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {
                    "type": "string",
                    "default": "damage_triage",
                    "enum": ["damage_triage", "dfmc_weather", "fire_spread_physics", "conformal_tasking"],
                },
            },
            "local_layers": {
                "title": "Optional Local GeoJSON/GeoParquet Overlay Paths",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {"type": "array", "items": {"type": "string"}},
            },
            "probe_live": {
                "title": "Enable Approved HTTPS Live Catalog Probe",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {"type": "boolean", "default": False},
            },
        },
        "outputs": _COMMON_OUTPUTS,
    },
    "honua-fire-run": {
        "id": "honua-fire-run",
        "version": "1.0.0",
        "title": "Honua Fire Offline Study Evaluation",
        "description": (
            "Run an auditable offline wildfire evaluation, generating a .firebundle, "
            "verbatim claims.json, and map_summary.geojson. Cloud dispatch is disabled by default."
        ),
        "jobControlOptions": ["sync-execute", "async-execute"],
        "outputTransmission": ["value", "reference"],
        "keywords": ["wildfire", "evaluation", "firebundle", "honua-fire"],
        "inputs": {
            "study_id": {
                "title": "Study Identifier",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {"type": "string", "default": "E5_MINI"},
            },
            "faulty": {
                "title": "Run Intentional Faulty Leakage Variant",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {"type": "boolean", "default": False},
            },
            "bbox_wgs84": {
                "title": "Optional AOI Bounding Box (WGS84)",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            },
            "cloud_dispatch_requested": {
                "title": "Request Cloud/Batch Dispatch",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {"type": "boolean", "default": False},
            },
            "allow_cloud_dispatch": {
                "title": "Explicit Cloud Dispatch Opt-In",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {"type": "boolean", "default": False},
            },
            "max_cost_usd": {
                "title": "Maximum Cloud Budget (USD, required if cloud dispatch enabled)",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {"type": "number", "exclusiveMinimum": 0},
            },
        },
        "outputs": _COMMON_OUTPUTS,
    },
    "honua-fire-verify": {
        "id": "honua-fire-verify",
        "version": "1.0.0",
        "title": "Honua Fire Offline Bundle Verification",
        "description": (
            "Verify .firebundle SHA-256 integrity, safe extraction bounds, and independent "
            "metric/claim recomputation offline."
        ),
        "jobControlOptions": ["sync-execute", "async-execute"],
        "outputTransmission": ["value", "reference"],
        "keywords": ["wildfire", "verify", "firebundle", "reproducibility"],
        "inputs": {
            "bundle_path": {
                "title": "Path to .firebundle Archive",
                "minOccurs": 1,
                "maxOccurs": 1,
                "schema": {"type": "string"},
            },
            "bbox_wgs84": {
                "title": "Optional AOI Bounding Box (WGS84)",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            },
        },
        "outputs": _COMMON_OUTPUTS,
    },
    "honua-fire-replay": {
        "id": "honua-fire-replay",
        "version": "1.0.0",
        "title": "Honua Fire Immutable Offline Bundle Replay",
        "description": (
            "Replay a .firebundle using a locally registered adapter without executing bundle "
            "code or mutating the original bundle; emits a separate immutable replay receipt."
        ),
        "jobControlOptions": ["sync-execute", "async-execute"],
        "outputTransmission": ["value", "reference"],
        "keywords": ["wildfire", "replay", "receipt", "firebundle"],
        "inputs": {
            "bundle_path": {
                "title": "Path to .firebundle Archive",
                "minOccurs": 1,
                "maxOccurs": 1,
                "schema": {"type": "string"},
            },
            "mode": {
                "title": "Replay Mode",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {
                    "type": "string",
                    "default": "cached-inputs",
                    "enum": ["cached-inputs", "archived-predictions"],
                },
            },
            "offline": {
                "title": "Offline Replay Mode",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {"type": "boolean", "default": True},
            },
            "actor": {
                "title": "Replay Actor Identity",
                "minOccurs": 0,
                "maxOccurs": 1,
                "schema": {"type": "string", "default": "author_self_replay"},
            },
        },
        "outputs": _COMMON_OUTPUTS,
    },
    "honua-fire-compare": {
        "id": "honua-fire-compare",
        "version": "1.0.0",
        "title": "Honua Fire Contract-Checked Bundle Comparison",
        "description": (
            "Compare two intact .firebundle archives only when their canonical EvaluationContract "
            "SHA-256 digests match identically; refuses with field-level differences otherwise."
        ),
        "jobControlOptions": ["sync-execute", "async-execute"],
        "outputTransmission": ["value", "reference"],
        "keywords": ["wildfire", "compare", "evaluation-contract", "firebundle"],
        "inputs": {
            "left_bundle_path": {
                "title": "Left .firebundle Path",
                "minOccurs": 1,
                "maxOccurs": 1,
                "schema": {"type": "string"},
            },
            "right_bundle_path": {
                "title": "Right .firebundle Path",
                "minOccurs": 1,
                "maxOccurs": 1,
                "schema": {"type": "string"},
            },
        },
        "outputs": _COMMON_OUTPUTS,
    },
}

_PROCESS_TO_ACTION: dict[str, str] = {
    "honua-fire-discover": "discover",
    "honua-fire-run": "run",
    "honua-fire-verify": "verify",
    "honua-fire-replay": "replay",
    "honua-fire-compare": "compare",
}


def list_processes(*, base_url: str = "") -> dict[str, Any]:
    """Return an OGC API - Processes ``GET /processes`` process list payload."""
    prefix = base_url.rstrip("/")
    summaries = []
    for pid, desc in _PROCESS_DESCRIPTORS.items():
        summaries.append(
            {
                "id": desc["id"],
                "version": desc["version"],
                "title": desc["title"],
                "description": desc["description"],
                "jobControlOptions": list(desc["jobControlOptions"]),
                "outputTransmission": list(desc["outputTransmission"]),
                "keywords": list(desc["keywords"]),
                "links": [
                    {
                        "href": f"{prefix}/processes/{pid}",
                        "rel": "self",
                        "type": "application/json",
                        "title": desc["title"],
                    },
                    {
                        "href": f"{prefix}/processes/{pid}/execution",
                        "rel": "http://www.opengis.net/def/rel/ogc/1.0/execute",
                        "type": "application/json",
                        "title": f"Execute {pid}",
                    },
                ],
            }
        )
    return {
        "conformsTo": list(OGC_CONFORMANCE_CLASSES),
        "processes": summaries,
        "links": [
            {
                "href": f"{prefix}/processes",
                "rel": "self",
                "type": "application/json",
                "title": "Honua Fire OGC Processes",
            }
        ],
    }


def get_process_description(process_id: str, *, base_url: str = "") -> dict[str, Any]:
    """Return an OGC API - Processes ``GET /processes/{processId}`` descriptor."""
    if process_id not in _PROCESS_DESCRIPTORS:
        raise KeyError(
            f"Unknown OGC process_id {process_id!r}; expected one of {sorted(_PROCESS_DESCRIPTORS)}."
        )
    prefix = base_url.rstrip("/")
    desc = json.loads(json.dumps(_PROCESS_DESCRIPTORS[process_id]))
    desc["links"] = [
        {
            "href": f"{prefix}/processes/{process_id}",
            "rel": "self",
            "type": "application/json",
            "title": desc["title"],
        },
        {
            "href": f"{prefix}/processes/{process_id}/execution",
            "rel": "http://www.opengis.net/def/rel/ogc/1.0/execute",
            "type": "application/json",
            "title": f"Execute {process_id}",
        },
    ]
    return desc


def execute_process(
    process_id: str,
    inputs: Mapping[str, Any],
    *,
    execution_mode: Literal["sync", "async"] = "sync",
    workdir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute an OGC API - Processes request via the Honua GP core engine.

    Returns an OGC execution response carrying exact verbatim core claim fields
    plus an ``application/geo+json`` ``map_summary`` output.
    """
    if process_id not in _PROCESS_TO_ACTION:
        raise KeyError(
            f"Unknown OGC process_id {process_id!r}; expected one of {sorted(_PROCESS_TO_ACTION)}."
        )
    if execution_mode not in {"sync", "async"}:
        raise ValueError(f"execution_mode must be 'sync' or 'async', got {execution_mode!r}.")

    job_id = f"job-{uuid.uuid4().hex[:12]}"
    created_at = datetime.now(UTC).isoformat()
    run_dir = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix=f"ogc_{process_id}_"))
    action = _PROCESS_TO_ACTION[process_id]

    params = dict(inputs)
    params["action"] = action
    params["job_id"] = job_id

    ctx = create_local_context(params=params, workdir=run_dir)
    gp_result = execute(ctx)

    finished_at = datetime.now(UTC).isoformat()
    result_file = run_dir / "result.json"
    map_file = run_dir / "map_summary.geojson"
    trace_file = run_dir / "trace.json"

    result_payload = json.loads(result_file.read_text(encoding="utf-8")) if result_file.is_file() else None
    map_payload = json.loads(map_file.read_text(encoding="utf-8")) if map_file.is_file() else None
    trace_payload = json.loads(trace_file.read_text(encoding="utf-8")) if trace_file.is_file() else None

    ogc_status = "successful" if gp_result.ok else "failed"
    outputs: dict[str, Any] = {}
    if result_payload is not None:
        outputs["result"] = {
            "mediaType": "application/json",
            "value": result_payload,
        }
    if map_payload is not None:
        outputs["map_summary"] = {
            "mediaType": "application/geo+json",
            "value": map_payload,
        }
    if trace_payload is not None:
        outputs["trace"] = {
            "mediaType": "application/json",
            "value": trace_payload,
        }

    return {
        "processID": process_id,
        "type": "process",
        "jobID": job_id,
        "status": ogc_status,
        "executionMode": execution_mode,
        "message": gp_result.message or "",
        "created": created_at,
        "finished": finished_at,
        "outputs": outputs,
    }
