# F007 — Wire the default prompt runner and protect model and export writes

Fixes [T010](T010-local-fastapi-websocket-server.md), commit `417d87fd4f51660d85c8806ec6b9472e9dfd4695`.

## Required changes in `cad/server/app.py`

1. `ServerState._resolve_prompt_runner() -> PromptRunner | None` calls `AgentLoop()` and catches the resulting TypeError. Even with `OPENAI_API_KEY` set, it returns None. Preserve injected runners. When configured, lazily construct and cache `AgentLoop(toolset=self.toolset, llm=OpenAICompatibleClient())` using `cad.agent.llm`. Retain the unconfigured response. Leave `cad/agent/loop.py` unchanged.
2. `commit_params_to_source(source, overrides) -> str` rewrites every matching declaration. With `class Other(Params): width = Param(9)` and `class PARAMS(Params): width = Param(10)`, committing width 15 changed both defaults. Target only the active model's PARAMS declarations. Preserve unrelated source and comments. For unresolved or ambiguous overrides, raise ValueError before writing so `POST /api/params/commit` returns 400 and retains pending edits.
3. `ServerState.export_step(output_path=None)` forwards arbitrary destinations to `CadToolset.export_step`, which joins them to the workspace without checking containment or file type. A caller can target `model.py` itself. Before exporting, require a resolved .step or .stp destination within the model workspace. Return HTTP 400 on source collisions, traversal outside the workspace or symlink escapes. Preserve the default filename and valid nested exports.

## Acceptance

Add offline regressions in `tests/test_server.py` using TestClient and real OCCT builds. Exercise `POST /api/prompt` with a dummy configured key and no injected runner, stubbing only the agent edit to verify constructor wiring, runner reuse and rebuild. Check unconfigured behavior, duplicate names across classes, an unresolved commit with unchanged source and dirty state, and rejected `POST /api/export-step` destinations with unchanged sentinel files. Verify a nested STEP export round-trips.

Run from the repository root. Both commands must exit 0.

```bash
uv run pytest tests/test_server.py -v
uv run ruff check cad/server/ tests/test_server.py
```
