# Honua Fire Analyst — NVIDIA NeMo Agent Toolkit (NAT) + Nemotron Example

This Apache-2.0 example wires an off-the-shelf **NVIDIA Nemotron** model through the
**NVIDIA NeMo Agent Toolkit (NAT)** to the five thin `honua-fire` MCP tools:

- `fire_discover` — regional data discovery (e.g., Paradise, CA vs. Lahaina, Maui)
- `fire_run` — offline study evaluation emitting `.firebundle`, `claims.json`, and `map_summary.geojson`
- `fire_verify` — offline SHA-256 integrity and independent recomputation check
- `fire_replay` — offline immutable replay receipt generation without mutating the original bundle
- `fire_compare` — contract-checked bundle comparison (refuses mismatched contracts with field diffs)

## Policy Guarantees

- **Zero fine-tuning in this release:** Uses off-the-shelf Nemotron weights (`fine_tuning: false`).
- **Cloud dispatch disabled by default:** `allow_cloud_dispatch: false`; any separately enabled
  cloud dispatch requires an explicit positive `max_cost_usd` budget cap.
- **Exact scientific wording:** The workflow references all three installed skills in `skills/`
  (`honua-fire-audit`, `honua-fire-discover`, `honua-fire-author-study`) and requires verbatim
  quoting of `claims.json`, `L1`–`L5` evidence levels, `checks_not_run`, limitations, failure
  states, and the banner **`Experimental scenario — no observed outcome`** on prospective forecasts.

## Local Offline Usage

Install the optional MCP extra if running the live MCP server binding:

```bash
uv sync --extra mcp
```

Or invoke the Python tool dispatcher directly offline without installing `mcp` or calling any remote API:

```python
from honua_fire.interfaces.mcp_server import dispatch_mcp_tool

res = dispatch_mcp_tool(
    "fire_discover",
    {
        "bbox_wgs84": [-156.71, 20.85, -156.65, 20.91],
        "as_of_time": "2023-08-08T22:00:00Z",
        "task": "damage_triage",
    },
)
print(res["claim_state"], res["banner"])
```
