# honua-fire

`honua-fire` decides what claims an AI agent doing fire-science research may make about a model.
It does not improve models; it makes a claim trustworthy, or refuses to make one.

This repository is being rebuilt stage by stage; stages 2, 3a, 3b, 3c, 4a, 4b, 4c, 5a, 5c, 5d and 5e exist so far.

Checks (offline, from the repo root, with `UV_OFFLINE=1`):

```bash
uv sync --extra dev && uv run pytest -q && uv run pytest -q -m slow
uv run ruff check src tests && uv run ruff format --check src tests && uv run mypy
wc -l src/honua_fire/*.py src/honua_fire/physics/*.py && git status --short
```
