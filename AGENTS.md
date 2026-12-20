# honua-fire repository rules

## Boundaries
- Standalone Apache-2.0 repository. Do NOT modify `honua-sdk-python`, `honua-nvidia-packs`, or other sibling repositories from tasks scoped to `honua-fire`.
- Zero AWS/cloud spend and zero network calls during inventory, tests, and offline replays.
- Zero raw raster downloads. Keep public fixtures small, redistributable, and free of workstation absolute paths.

## Licensing & Security
- Core and optional software/data dependencies MUST satisfy `honua_fire.policy.DEFAULT_LICENCES`.
- `pyretechnics` and copyleft/noncommercial/share-alike/no-derivatives/proprietary/unknown licenses are prohibited.
- Never load or emit pickle/joblib/dill executable serializations. Handle `.firebundle` archives exclusively through `honua_fire.bundle` and outbound HTTPS checks through `honua_fire.netguard`.
- Block `/vsi*` GDAL virtual paths, non-HTTPS URLs, redirects, private IPs, and cloud IMDS endpoints.

## Scientific Integrity
- Numbers from historical California studies are audit references, never tuning targets. If recomputed values diverge, preserve both runs and diagnose the first divergent stage.
- Create immutable `EvaluationContract` instances before scoring. Refuse comparisons when contract digests differ and display field-level diffs.
- Distinguish `PASS`, `FAIL`, `NOT_RUN`, and `NOT_APPLICABLE` (with mandatory reasons for omissions).
- Never infer practical equivalence from overlapping intervals or a zero-crossing confidence interval.

## Commits & Testing
- Run `uv run pytest -q` and `uv run ruff check src tests` before finishing.
- Author commits as `Mike McDougall <mike@honua.io>` without AI attribution.
