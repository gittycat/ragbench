## Project Status

**In development, not in production — no data migration needed.** Schema
changes can assume all volumes are disposable (`docker compose down -v` and
reinit, or an idempotent `init.sql` re-run) rather than requiring a real
migration path. Do not propose or build migration tooling (Alembic, etc.) for
this reason alone.

> ⚠️ **REMOVE THIS SECTION** once this project goes to production (timing
> unknown as of 2026-08-29). At that point, data migration must be planned for
> — re-open `docs/suggestions.md` §7.2 (no database migrations run) as a real
> blocker, not an accepted demo trade-off.

## Library and Tool documentation
Use the Svelte MCP server for any Svelte related coding, question or documentation.

## Development Documentation

Architecture, API reference, database patterns, configuration, eval framework, testing,
observability, PII masking, CI/CD, and design rationale: see `docs/internal/INDEX.md` —
load a topic with the `dev-docs` skill rather than reading everything.

Operator-facing procedure (deploying, configuring, tuning, running evals) lives in
`docs/guide/INDEX.md`. Known defects and improvement proposals are in
`docs/suggestions.md` — check it before "fixing" something that is already recorded.

## Python

### Prefer Functions Over Classes
- Use module-level functions instead of classes for stateless operations
- Avoid singleton pattern (`_instance = None` + `get_instance()`) - just use functions
- Classes are appropriate for: stateful objects, resource lifecycle management, framework integration

### Documentation
- Skip docstrings on private helpers - use inline comments if non-obvious
- Type hints replace parameter/return documentation
- Keep public API docstrings to one line when possible

## Gotchas

### Docling + LlamaIndex
- Use `DoclingReader(export_type=DoclingReader.ExportType.JSON)` — DoclingNodeParser requires JSON

### Docker Build
- The rag-server image installs exactly what `uv.lock` pins (`uv sync --frozen`). After changing `pyproject.toml`, run `uv lock`
- On Linux, `[tool.uv.sources]` takes PyTorch from the CPU-only index; `torch` is a direct dependency only so that applies
- Includes gcc, g++, make for packages without a wheel

### Integration Tests
- **No separate test-runner service** — tests reuse the `rag-server` service definition to avoid config drift (env, secrets, volumes, networks)

## Common Issues

- **Docker build fails or misses a package:** `uv.lock` is out of date with `pyproject.toml`; run `uv lock` in `services/rag_server`
- **Reranker slow on first query:** the model loads lazily and is cached process-wide; `just init` pre-caches it so boot fails fast instead of the first query paying for a download
- **task-worker issues:** `docker compose logs task-worker` — auto-restarts, stuck tasks reset after 1 hour
- **Slow processing:** contextual retrieval's per-chunk LLM calls dominate ingestion time (unmeasured — see `docs/suggestions.md` §5.3)
