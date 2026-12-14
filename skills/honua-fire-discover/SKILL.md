---
name: honua-fire-discover
description: "Use when an agent or GIS analyst must discover candidate geospatial, weather, fuel, elevation, and damage datasets for a wildfire area of interest, date, and task with honua-fire discover, surfacing regional fallbacks, temporal availability caveats, unsupported scenarios, and prospective forecast disclaimers."
---

# honua-fire Regional Discovery and GIS Analyst Workflow

Discover what public-domain and permissive open-license datasets actually exist for a wildfire area of interest (AOI), UTC cutoff date, and analysis task — and report transparently what is missing, delayed, regionally degraded, or unsupported before anyone runs a model.

## 1. Run `honua-fire discover` with Explicit AOI, Date, Task, and Overlays

Provide an explicit AOI geometry or bounding box, UTC target date/cutoff, wildfire task, and any optional local `GeoJSON` or `GeoParquet` overlays (for example, local building footprints, parcel frames, or station rosters):

```bash
# Offline catalog snapshot discovery (default — zero network calls)
uv run honua-fire discover \
  --aoi aoi.geojson \
  --date 2023-08-08T18:00:00Z \
  --task postfire-triage \
  --overlay local_footprints.parquet \
  --offline \
  --json

# Optional live probe (only when explicitly authorized; uses curated HTTPS allowlist, no redirects)
uv run honua-fire discover \
  --aoi aoi.geojson \
  --date 2023-08-08T18:00:00Z \
  --task active-front \
  --overlay local_parcels.geojson \
  --live \
  --json
```

Curated public/open-license sources evaluated by `honua-fire discover`:
- **Perimeters & incidents:** GeoPlatform, NIFC WFIGS
- **Optical imagery:** Earth Search STAC (Sentinel-2 L2A — inspect `s2:processing_baseline` and `earthsearch:boa_offset_applied` so PB04+ `-1000` DN offsets are never double-subtracted)
- **Weather:** NOAA weather archives and operational feeds (CONUS HRRR with LCC grid-to-earth wind rotation metadata, global GFS, and Hawaii regional products where available)
- **Fuels & terrain:** LANDFIRE fuels/canopy layers (flagging decimeter `CH / 10` height scaling), USGS 3DEP elevation and LiDAR (verifying GPS-time ranges predate cutoff, not project names)
- **Active fire & ground networks:** NASA FIRMS, RAWS / DFMC surface station networks (surfacing sensor QC flags such as stuck `PPEC1`, spiking `BVRC1`, or mislocated `MBUC1`)
- **Damage labels:** Publicly redistributable post-fire damage inspection datasets (for retrospective/historical validation only; never available at prospective cutoff; distinguish **structures** from "homes")

Always distinguish **catalog eligibility** (a product covers the AOI/date in a catalog snapshot) from a **successfully retrieved, verified input** (bytes retrieved, SHA-256 hashed, rights checked, NetCDF axis orientation such as `GDAL_NETCDF_BOTTOMUP=NO` verified, and temporal availability verified).

## 2. Enforce Temporal Availability and Licensing Discipline

For every discovered source, report in UTC:
- Observation or forecast valid time, issue time, publication time, retrieval evidence, revision, and feature readiness.
- Explicit `AvailabilityMode`:
  - `archive_verified`: evidence proves the exact vintage was accessible by cutoff (distinguish actual retrieval from documented historical availability).
  - `modelled_latency`: declared delivery-delay assumptions; report sensitivity to slower delivery and prohibit claims of observed operational availability.
  - `unknown`: explicitly retrospective description only; exclude later revisions and hindsight scene selection from operational comparisons.
- Explicit license check: admit only permissive open-source or public-domain terms (`Apache-2.0`, `MIT`, `BSD`, `ISC`, `CC0`, `CC-BY`, `OpenMDW-1.1`, `MPL-2.0`, `ODC-BY-1.0`, `US Public Domain`). Reject non-commercial (`CC-BY-NC-*`), commercial, proprietary, or unknown licenses and name the blocking license.

## 3. Surface Regional Fallbacks and Caveats (Paradise, CA vs Lahaina, Maui)

Never assume continental US (CONUS) data density, resolution, or fuel fidelity transfers outside CONUS. Test and report regional differences explicitly — for example, comparing **Paradise, California** against **Lahaina, Maui** on the same task:

| Dimension | Paradise, California (CONUS) | Lahaina, Maui (Hawaii) | Required Analyst Disclosure |
|---|---|---|---|
| Weather domain & resolution | CONUS hourly HRRR (3 km) available | Outside CONUS HRRR domain; assess GFS or available Hawaii regional weather products | Report fallback product, grid resolution gap, and whether hourly mesoscale forcing is absent |
| Optical imagery & clouds | Seasonal dry clear skies typical, still check post-event smoke/cloud cover | Persistent trade-wind and orographic cloud cover can block Sentinel-2 scenes near cutoff | Report cloud fraction, first clear acquisition date, and capture lag |
| Fuels & canopy | LANDFIRE CONUS fuels & canopy coverage | Non-native tropical/invasive grass fuels and island-specific LANDFIRE caveats | Flag fuel-model limitations and canopy vintage vs cutoff |
| Station networks & truth | Dense California RAWS/DFMC stations and historical CAL FIRE DINS labels | Sparse local validation networks and missing local validation/damage labels for many tasks | Flag missing validation truth; keep non-California scenarios outside California evidence totals |

For every regional discovery output, explicitly surface: geographic coverage, temporal availability, spatial resolution differences, license status, cloud and fuel limitations, and missing ground truth.

## 4. Refuse Unsupported Scenarios Clearly

When minimum required inputs for the requested AOI, UTC cutoff, and task are missing or blocked (for example, no valid weather forcing for the domain, 100% cloud-occluded optical imagery with no permitted fallback, missing day-specific `data/causal_chips/`, missing pre-ignition footprints/LiDAR, non-permissive license, or absent truth labels for a skill claim):
- Return an **unsupported scenario** (`INSUFFICIENT_EVIDENCE`) listing every specific missing input gap and the exact blocking reason.
- Never silently substitute retrospective clear-scene imagery, post-ignition footprints, wrong-vintage canopy, or uncurated third-party datasets to make a workflow appear runnable.
- Never fabricate coverage statistics, AUROC/RMSE values, or claim an input was retrieved when only catalog metadata was checked.

## 5. Display Mandatory Disclaimers on Prospective Forecasts

Whenever a scenario is prospective and has no observed outcome (`ClaimState`: `FORECAST_NO_TRUTH`):
- You **MUST** display this exact warning prominently:

  > **Experimental scenario — no observed outcome**

- State explicitly that no skill verdict is available (`FORECAST_NO_TRUTH`).
- Never call an `INTACT` artifact or prospective forecast "verified", "accurate", or "validated", and never issue operational certification or incident-response recommendations.

## 6. Enforce Network and Source Safety Guardrails

- Default to **offline catalog snapshots** (`--offline`); enable live probes only when explicitly requested and keep live discovery completely disabled during `verify` and `replay`.
- Live discovery may contact **only** approved curated HTTPS endpoints with bounded request budgets and HTTP redirects disabled.
- **Never scrape arbitrary uncurated URLs**, follow redirects, access private/link-local IP ranges or cloud metadata (IMDS) endpoints, or pass GDAL `/vsi*` remote virtual paths.
- Local overlays (`GeoJSON`, `GeoParquet`) must be read as non-executable data formats only and validated for CRS, geometry validity, and vintage relative to the cutoff.

## Anti-patterns

- **Scraping arbitrary uncurated URLs**, enabling HTTP redirects, or bypassing the approved HTTPS source allowlist during discovery.
- **Assuming CONUS products exist everywhere** (for example, assuming HRRR covers Maui or hiding GFS/regional resolution, cloud, grass-fuel, and missing-validation caveats).
- **Ignoring radiometry, NetCDF, scaling, or sensor metadata** (`earthsearch:boa_offset_applied`, `GDAL_NETCDF_BOTTOMUP=NO`, `LANDFIRE CH / 10`, HRRR LCC wind rotation, or stuck/spiking/mislocated stations like `PPEC1`/`BVRC1`/`MBUC1`).
- **Forcing an unsupported scenario through** by substituting retrospective clear-scene chips, post-ignition footprints, or unverified proxy datasets instead of refusing with specific gaps (`INSUFFICIENT_EVIDENCE`).
- **Omitting the mandatory `Experimental scenario — no observed outcome` warning** on a prospective forecast (`FORECAST_NO_TRUTH`), fabricating metrics, or calling an `INTACT` forecast "verified".
- **Confusing catalog eligibility with verified data retrieval**, or conflating `modelled_latency` / `unknown` availability with `archive_verified` operational access.
- **Recommending commercial, proprietary, non-commercial (`CC-BY-NC-*`), or unknown-license datasets**, or enabling live discovery during `verify` or `replay`.
