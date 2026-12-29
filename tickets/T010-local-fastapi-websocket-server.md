# T010: Local FastAPI + WebSocket Daemon (`cad/server/`)

**Dependencies:** T008

## Scope

Implement the thin (~250–400 LOC) local FastAPI + WebSocket server under `cad/server/` that powers the Three.js browser viewer (`T006`). It watches `model.py` for filesystem edits using `watchfiles`, executes builds via `CadToolset` / `build_model`, serves `.glb`, `pick_map.json`, `BuildReport`, and static `viewer/dist/` assets, streams live build/selection/agent events over WebSocket `/ws`, persists clicked faces from the browser into `SelectionStore` (making them immediately readable by `get_human_selection`), handles live parameter overrides with commit-to-`model.py` and revert, exposes natural-language edit prompts via `PromptRunner`, and exports STEP files.

## Files to Create / Modify

- `cad/server/__init__.py` (create)
- `cad/server/watcher.py` (create: async `watchfiles` watcher for `model.py` triggering debounced rebuilds)
- `cad/server/app.py` (create: `ServerState`, `ConnectionManager`, `commit_params_to_source(...)`, `create_app(...)`, `run_server(...)`)
- `tests/test_server.py` (create)

## Concrete Interfaces & APIs

### `cad/server/app.py`
- `commit_params_to_source(source: str, overrides: Mapping[str, Any]) -> str`:
  - Uses Python `ast` / targeted regex replacement on `Param(default=...)` declarations inside `model.py` to update default parameter values cleanly without corrupting comments or unrelated code.
- `class ConnectionManager`:
  - Manages active WebSocket clients and broadcasts JSON events (`build_started`, `build_complete`, `selection_updated`, `agent_progress`).
- `create_app(model_path: Path, kernel: str = "occt", static_dir: Path | None = None, prompt_runner: PromptRunner | None = None, enable_watcher: bool = True) -> FastAPI`:
  - Initializes `CadToolset(workspace=model_path.parent, default_model=model_path.name, default_kernel=kernel)` and `SelectionStore(model_path.parent)`.
  - Runs an initial build on startup (or lazily on first `/api/state` if not yet built).
  - Exact HTTP & WebSocket routes (matching `T006` `viewer/src/api.ts`):
    - `GET /api/state` -> `{ "report": BuildReport | null, "selection": SelectionContext | null, "model_path": str, "dirty_params": bool }`
    - `GET /api/model.glb` -> streams latest `.glb` (`media_type="model/gltf-binary"`)
    - `GET /api/pick-map` -> returns latest `pick_map.json`
    - `GET /api/contact-sheet` -> streams latest `views/contact_sheet.png` (`media_type="image/png"`)
    - `POST /api/selection` -> accepts `SelectionContext`, saves to `SelectionStore` (immediately visible to `CadToolset.get_human_selection()` and MCP server!), broadcasts `selection_updated` over `/ws`, returns `{ "ok": True, "selection": ... }`
    - `POST /api/params` -> accepts `{ "params": dict[str, Any] }`, triggers `build_model` with `params_override`, marks `dirty_params = True`, broadcasts `build_started` & `build_complete`, returns `BuildReport` JSON
    - `POST /api/params/commit` -> updates `model.py` defaults via `commit_params_to_source(...)`, clears overrides (`dirty_params = False`), rebuilds, broadcasts `build_complete`, returns `{ "ok": True, "report": ... }`
    - `POST /api/params/revert` -> clears overrides (`dirty_params = False`), rebuilds from `model.py`, broadcasts `build_complete`, returns `{ "ok": True, "report": ... }`
    - `POST /api/prompt` -> accepts `{ "prompt": str, "selection": SelectionContext | None = None }`. Uses injected `prompt_runner`, or lazily constructs `AgentLoop` (if available & configured), broadcasts `agent_progress` & `build_complete`, returns `{ "ok": bool, "summary": str, "report": BuildReport | null }`
    - `POST /api/export-step` -> accepts `{ "output_path": str | None = None }`, exports STEP via `CadToolset.export_step(...)`, returns `{ "ok": bool, "path": str, "roundtrip_valid": bool }`
    - `WS /ws` -> subscribes client to live JSON notifications; immediately sends current `build_complete` snapshot if available.
  - If `static_dir` exists (e.g. `viewer/dist/`), mounts static files at `/` so `cad serve` serves the compiled Three.js app directly.
- `run_server(model_path: Path, host: str = "127.0.0.1", port: int = 8765, kernel: str = "occt", static_dir: Path | None = None) -> None`: runs `uvicorn.run(...)`.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_server.py -v
uv run ruff check cad/server/ tests/test_server.py
```

`tests/test_server.py` MUST verify using FastAPI `TestClient` (with real `OcctKernel` builds, zero geometry mocks):
1. `GET /api/state`, `GET /api/model.glb`, `GET /api/pick-map`, and `GET /api/contact-sheet` return valid 200 responses with non-empty payloads.
2. `POST /api/selection` persists `SelectionContext` so `CadToolset.get_human_selection()` immediately returns the exact clicked face and provenance, and broadcasts `selection_updated` to a connected `/ws` client.
3. `POST /api/params` rebuilds with updated geometry volume (e.g., increasing box width changes `report["bodies"][0]["volume"]`), `POST /api/params/revert` restores original volume, and `POST /api/params/commit` updates `model.py` on disk so subsequent builds preserve the new default.
4. `POST /api/prompt` invokes an injected `PromptRunner`, updates `model.py`, triggers rebuild, and returns updated `BuildReport`.
5. `POST /api/export-step` writes and verifies a real STEP file.

## Out of Scope

- Do NOT modify `viewer/` (`T006`), `cad/agent/loop.py` (`T009`), or `cad/cli.py` (`T014`).
