# honua-fire Agent Skills

Apache-2.0 Agent Skills for `honua-fire`, so AI coding and GIS agents audit wildfire modeling claims, run regional data discovery, and onboard new studies rigorously without hallucinating metrics or bypassing scientific and security guardrails.

## Included Skills

| Skill | Path | Purpose |
|---|---|---|
| `honua-fire-audit` | [honua-fire-audit/SKILL.md](honua-fire-audit/SKILL.md) | Audit, reproduce, verify, replay, compare, and summarize wildfire modeling claims (`inventory` -> `challenge` -> `run` -> `verify` -> `replay` -> `compare` -> `summarize-suite`) under `L1`–`L5` evidence levels and exact `ClaimState` rules. |
| `honua-fire-discover` | [honua-fire-discover/SKILL.md](honua-fire-discover/SKILL.md) | Discover curated public datasets and optional local GeoJSON/GeoParquet overlays for an AOI, UTC date, and wildfire task with `honua-fire discover`, surfacing regional fallbacks, temporal caveats, unsupported scenarios, and prospective forecast disclaimers. |
| `honua-fire-author-study` | [honua-fire-author-study/SKILL.md](honua-fire-author-study/SKILL.md) | Onboard new wildfire models, adapters, study runners, and paired clean/faulty fixtures with frozen `EvaluationContract` definitions, permissive open-source/public-domain licensing, explicit `fit`/`calibrate`/`predict`/`decide` stages, and zero pickle/SSRF/workstation paths. |

All skills in this directory are licensed under **Apache-2.0** (see `../LICENSE`) and are designed for offline-first verification with zero AWS spend and zero workstation-specific paths.

## Registering and Installing Skills

Clone or check out `honua-fire` to a durable local directory, then register the skills for your agent runtime. Run all shell commands from the repository root (`honua-fire/`).

### 1. Antigravity (`agy`)

Antigravity automatically discovers skills from workspace `.agents/skills/<name>/SKILL.md`, user `~/.agents/skills/<name>/SKILL.md`, or global `~/.gemini/config/skills/<name>/SKILL.md` (and via `.agents/skills.json`).

**User-level install (recommended across projects):**

```bash
repo_root="$(pwd -P)"
mkdir -p "$HOME/.agents/skills"
for skill in honua-fire-audit honua-fire-discover honua-fire-author-study; do
  ln -sfn "$repo_root/skills/$skill" "$HOME/.agents/skills/$skill"
done
```

**Workspace-only install (scoped to one project):**

```bash
repo_root="$(pwd -P)"
mkdir -p .agents/skills
for skill in honua-fire-audit honua-fire-discover honua-fire-author-study; do
  ln -sfn "$repo_root/skills/$skill" ".agents/skills/$skill"
done
```

### 2. Claude Code

Claude Code discovers user skills under `~/.claude/skills/<name>/SKILL.md` (or project-scoped `.claude/skills/<name>/SKILL.md`).

```bash
repo_root="$(pwd -P)"
mkdir -p "$HOME/.claude/skills"
for skill in honua-fire-audit honua-fire-discover honua-fire-author-study; do
  ln -sfn "$repo_root/skills/$skill" "$HOME/.claude/skills/$skill"
done
```

Start a new Claude Code session and confirm all three skills appear in `/skills`.

### 3. Codex

Codex loads local skills from the shared user location `~/.agents/skills/<name>/SKILL.md` and reads optional UI metadata from `agents/openai.yaml`. A Claude-only link in `~/.claude/skills/` does **not** register a skill for Codex.

```bash
repo_root="$(pwd -P)"
mkdir -p "$HOME/.agents/skills"
for skill in honua-fire-audit honua-fire-discover honua-fire-author-study; do
  ln -sfn "$repo_root/skills/$skill" "$HOME/.agents/skills/$skill"
done
```

Start a fresh Codex session, verify the skills appear in `/skills`, and invoke them explicitly with `$honua-fire-audit`, `$honua-fire-discover`, or `$honua-fire-author-study`.

### 4. NVIDIA NeMo Agent Toolkit (NAT)

Use an off-the-shelf Nemotron model in a NeMo Agent Toolkit workflow paired with the `honua-fire` MCP tools (`discover`, `run`, `verify`, `replay`, `compare`) or CLI tool wrappers, and load the relevant `SKILL.md` text into the workflow's system instructions:

```yaml
# Example NeMo Agent Toolkit workflow snippet (offline-first, no fine-tuning)
general:
  use_uvloop: true

functions:
  honua_fire_mcp:
    _type: mcp_client
    server:
      transport: stdio
      command: uv
      args: ["run", "honua-fire", "mcp-serve", "--offline"]

llms:
  nemotron:
    _type: openai
    model_name: nvidia/llama-3.3-nemotron-super-49b-v1
    temperature: 0.0

workflow:
  _type: react_agent
  tool_names: [honua_fire_mcp]
  llm_name: nemotron
  system_prompt: |
    Follow the honua-fire-audit and honua-fire-discover SKILL.md rules verbatim.
    Quote claims.json fields (claim_id, state, contract_digest, evidence_level,
    run_id) unchanged. Never paraphrase INCONCLUSIVE as equivalence, never call
    an INTACT bundle "verified" on prospective forecasts, and keep cloud
    dispatch disabled unless explicitly budgeted.
```

Guardrails for NAT deployments:
- Preserve `claims.json` claim text, `ClaimState`, `evidence_level`, `contract_digest`, and `run_id` verbatim in every response.
- Keep cloud dispatch disabled by default; any separately enabled cloud execution requires an explicit user budget.
- No model fine-tuning is used or required.

## Validating the Skills Package

Run the offline skill lint suite and Ruff checks from the repository root:

```bash
uv run pytest tests/test_skills_lint.py -v
uv run ruff check tests/test_skills_lint.py
```
