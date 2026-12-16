# honua-fire

`honua-fire` decides what claims an AI agent doing fire-science research may make about a model.
It does not improve models; it makes a claim trustworthy, or refuses to make one.

This repository is being rebuilt stage by stage; stages 2 to 5b and 5g exist so far.

Command line and MCP server (optional extra `honua-fire[mcp]`):

```bash
honua-fire [--workspace DIR] [--policy FILE] COMMAND ...
# declare CONTRACT | check-fit CONTRACT PLAN
# check-run CONTRACT RECORD PREDICTIONS --enrolment FILE | canary RECORD TRUTH OUT
# evaluate CONTRACT RECORD PREDICTIONS --enrolment FILE [--truth FILE] [--rerun R P]...
# bundle CONTRACT RECORD PREDICTIONS --enrolment FILE [--truth FILE] [--rerun R P]... --out FILE [--without-truth]
# replay BUNDLE | report BUNDLE OUT | check-report TEXT [BUNDLE]...
honua-fire-mcp [--workspace DIR] [--policy FILE]
```

Offline checks (with `UV_OFFLINE=1`): `uv sync --extra dev && uv run pytest -q && uv run ruff check src tests && uv run mypy`
