# honua-fire

`honua-fire` decides what claims an AI agent doing fire-science research may make about a model.
It does not make a model better; it makes a claim about a model trustworthy, or refuses to make one.

## Prior Work

Every non-synthetic contract carries a `prior_work` block recording the version and digest of a read-only register of published results, the parts of the question with their verdicts (`known`, `partly_known`, or `not_found`), and the search record. `declare` checks that block against the register folder configured in `--policy` and refuses without touching the ledger if anything disagrees; reports then state which parts replicate published work and never claim a result is new. Before declaring, run `honua-fire sources` (or the `sources` MCP tool) to list the nine packaged data source cards sorted by id. Each source card's citations may also record publisher statements for six content topics (`coverage`, `grid`, `cadence`, `variables`, `members`, and `attributes`), which `sources` prints so agents can tell what each source holds. Run `honua-fire propose CANDIDATES` (or the `propose` MCP tool) to check a candidate list against the register and source cards and record it with any findings in `candidates.jsonl` for operator inspection. Configure `studies_file` in `--policy` with a `honua.fire.studies.v1` JSON index of studies already run in this project, and run `honua-fire studies` (or the `studies` MCP tool) to print them and their digest. When `studies_file` is set, `propose` checks the candidate list's `studies_digest` and `overlaps` entries against that index and flags any mismatch or unknown study id. Each card printed by `sources` includes an `allowed` boolean reflecting the active policy's `licences_allowed`, and `bundle --out` documents that the output file ends in `.firebundle`. Contracts of one `study_id` declared together with equal `family_size` (at most that many) whose predictions are logged without `--truth` before any truth look do not mark each other's clusters as seen, and `split.clusters_disjoint` includes a reason on `PASS` when fitted and scored clusters share labels under different namespaces. The ninth packaged source card, `gem15`, records a static elevation dataset licensed under `cc-by-4.0`, which the default policy allows.

## Attempts Log

Every CLI command (except `telemetry`) and every MCP tool appends one JSON line to `attempts.jsonl` in the workspace for operator inspection, recording both completed and refused calls without affecting verdicts, checks, or exit codes. Run `honua-fire telemetry` from the command line to print a summary of the log; there is no telemetry tool in the MCP server. To view one or more studies in a browser, run `python3 -I tools/telemetry_page.py OUT.html WORKSPACE...`, which builds a single HTML page from each workspace's `attempts.jsonl`, `ledger.jsonl`, and `candidates.jsonl` using only the standard library. The page summarizes candidate questions, prior-work verdicts, furthest steps reached, refusals, failed checks, and evaluation verdicts. Pass `--watch SECONDS` to rewrite the page at that interval and have the browser reload it automatically.

## Quickstart

Run the six steps on the bundled synthetic study from an empty directory (or pass `--workspace DIR` before each command):

```bash
honua-fire demo clean
honua-fire declare contract.json
honua-fire check-fit contract.json plan.json
honua-fire check-run contract.json record.json predictions.parquet --enrolment enrolment.parquet
honua-fire evaluate contract.json record.json predictions.parquet --enrolment enrolment.parquet --truth truth.parquet --rerun rerun_control.json rerun_control.parquet --rerun rerun_mirror.json rerun_mirror.parquet --rerun rerun_draw.json rerun_draw.parquet
honua-fire bundle contract.json record.json predictions.parquet --enrolment enrolment.parquet --truth truth.parquet --rerun rerun_control.json rerun_control.parquet --rerun rerun_mirror.json rerun_mirror.parquet --rerun rerun_draw.json rerun_draw.parquet --out study.firebundle
honua-fire replay study.firebundle
honua-fire report study.firebundle report.md
honua-fire check-report report.md study.firebundle
```

## References

See [docs/REFORMS.md](docs/REFORMS.md) for where a bundle answers each item of the REFORMS checklist and which items remain the author's responsibility.

- MCP server (optional extra `honua-fire[mcp]`): `honua-fire-mcp [--workspace DIR] [--policy FILE]`
- Agent skill: `skills/honua-fire-study/SKILL.md`
- Specification: `docs/SPEC.md`
- Offline checks (with `UV_OFFLINE=1`): `uv sync --extra dev && uv run pytest -q && uv run ruff check src tests && uv run mypy`
