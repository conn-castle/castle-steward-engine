# Engine conventions

- Every agent result must be submitted through a tool that validates it.
- Never parse agent messages or logs for results.
- Do not parse human-readable text or add special handling for specific bots, reviewers, or CLI output; use structured APIs instead. If a tool does not return structured data, ask before adding text matching.
- Define application data with Pydantic models.
- Reject unknown input fields. Keep identifiers immutable.
- Never maintain legacy code.
- Import skills required by built-in Engine workflows into `castle-steward-engine`, bundle them under `_skills/`, and inject their instructions directly with `allowed_skills=()`. Never load them from the target repository.
- Store multi-step history as append-only event records and derive current views from it.
- Rely on session continuation; pass continued sessions only their current target and genuinely new inputs, keeping independent reviewers isolated.
- Never symlink `.venv` across linked Git worktrees; run `uv sync --frozen` for an isolated worktree `.venv`.

## Paved Roads

Default to these established patterns (if you deviate, say why):

- **Persistence:** `SQLModel` tables + Alembic migrations in `store.py` (single `engine.db`); keep control-plane reads and scheduling in SQLite and treat LangGraph checkpoints as private to workflow execution.
- **Config / settings:** Put operator-tunable thresholds and limits in typed settings/config rather than module constants: engine/server env settings in `EngineSettings` / `ServeSettings` (constructed only in `cli.py`), and coding workflow policy in `CodingConfig` / `CodingSettings` (`castle_steward_coding/config.py`, snapshotted in checkpoints). Fixed internal policy nobody needs to tune stays in code.
- **Domain & wire schemas:** frozen Pydantic `BaseModel` with `extra="forbid"` on external boundaries (`status.py`, `sdk/waits.py`, `sdk/events.py`, `serve.py`); stored DB JSON readers may ignore additive unknown fields for cross-version compatibility.
- **State machines & enums:** `StrEnum` (`status.py`, `sdk/events.py`, `sdk/waits.py`).
- **Errors:** all engine exceptions in `errors.py`, subclassing `EngineError`.
- **HTTP & SSE:** Starlette + `sse-starlette` + `uvicorn` in `serve.py`, delegating blocking work via `run_in_threadpool`.
- **Boundary enforcement:** encode sharp architectural invariants as AST/subprocess checks in `tests/test_boundaries.py`.
