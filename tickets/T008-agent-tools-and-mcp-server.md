# T008: Agent Tool Surface & MCP Stdio Server (`cad/agent/`)

**Dependencies:** T007

## Scope

Implement the exact 6 minimal agent tools specified in `ARCHITECTURE.md` §4 (`build_and_verify`, `inspect_entities`, `measure`, `render_custom_view`, `export_step`, `get_human_selection`), a workspace-backed `SelectionStore` shared with the local HTTP/WS server, and a thin MCP stdio server (`cad/agent/mcp_server.py`) exposing those exact 6 tools to external coding agents (Claude Code, Codex, Antigravity, etc.).

## Files to Create / Modify

- `cad/agent/__init__.py` (create)
- `cad/agent/tools.py` (create: `SelectionStore`, `CadToolset`, `PromptRunner` Protocol)
- `cad/agent/mcp_server.py` (create: MCP stdio server via official `mcp` Python SDK)
- `tests/test_agent_tools_mcp.py` (create)

## Concrete Interfaces & APIs

### `cad/agent/tools.py`
- `class SelectionStore(workspace: Path)`:
  - Persists latest `SelectionContext` atomically to `<workspace>/.cad-cache/selection.json`.
  - `set_selection(ctx: SelectionContext | None) -> None`
  - `get_selection() -> SelectionContext | None`
- `class PromptRunner(Protocol)`:
  - `def run_edit(self, model_path: Path, prompt: str, selection: SelectionContext | None = None, kernel: str = "occt") -> dict[str, Any]: ...`
  - Shared contract so `cad/server/app.py` (`T010`) and `cad/agent/loop.py` (`T009`) integrate cleanly without circular imports.
- `class CadToolset(workspace: Path, default_model: str = "model.py", default_kernel: str = "occt")`:
  - Implements the exact 6 canonical tools returning JSON-serializable dicts:
    1. `build_and_verify(path: str | None = None, params_override: dict[str, Any] | None = None, run_sweep: bool = False, kernel: str | None = None) -> dict[str, Any]`:
       - Invokes `build_model(...)` from `cad/runtime/sandbox.py`, remembers the latest built model path/options, returns `BuildReport.model_dump()` including `contact_sheet` path.
    2. `inspect_entities(body: str, kind: Literal["face", "edge"] = "face", filter: dict[str, Any] | None = None, path: str | None = None) -> dict[str, Any]`:
       - Reads `pick_map.json` from the latest build (building first if needed) and filters entities by optional keys in `filter`: `geom_type`, `min_area`, `max_area`, `radius`, `radius_tol`, `provenance_contains`, `normal_axis` (`"X"|"Y"|"Z"|"-X"|"-Y"|"-Z"`), `limit` (default 50).
       - Returns `{"body": body, "kind": kind, "count": int, "entities": list[dict]}`.
    3. `measure(body_a: str, body_b: str | None = None, path: str | None = None, kernel: str | None = None) -> dict[str, Any]`:
       - Invokes `measure_model(...)` and returns exact `mass_properties` for `body_a`, plus `min_distance` and `interference` when `body_b` is given.
    4. `render_custom_view(camera: dict[str, Any], section_plane: dict[str, Any] | None = None, highlight_entities: list[dict[str, Any]] | None = None, bodies: list[str] | None = None, path: str | None = None, output_path: str | None = None) -> dict[str, Any]`:
       - Parses `CameraSpec` & `SectionPlaneSpec`, calls `render_model_custom_view(...)`, returns `{"ok": True, "image_path": str, "width": int, "height": int}`.
    5. `export_step(output_path: str, path: str | None = None, kernel: str | None = None, verify_roundtrip: bool = True) -> dict[str, Any]`:
       - Invokes `export_model_step(...)` and returns `{"ok": bool, "output_path": str, "roundtrip_valid": bool, "volume_drift_pct": float, "body_count": int}`.
    6. `get_human_selection() -> dict[str, Any]`:
       - Reads latest `SelectionContext` from `SelectionStore`. Returns `{"has_selection": False, "selection": None}` or `{"has_selection": True, "selection": SelectionContext.model_dump()}`.

### `cad/agent/mcp_server.py`
- `create_mcp_server(workspace: Path, default_model: str = "model.py", default_kernel: str = "occt")`:
  - Uses `mcp.server.fastmcp.FastMCP` (or low-level `mcp.server.Server`) to register the exact 6 tool names:
    - `build_and_verify`
    - `inspect_entities`
    - `measure`
    - `render_custom_view`
    - `export_step`
    - `get_human_selection`
  - Every tool validates inputs and returns structured JSON text content (plus image path metadata where relevant).
- `run_mcp_stdio(workspace: Path, default_model: str = "model.py", default_kernel: str = "occt") -> None`: runs the stdio MCP transport.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_agent_tools_mcp.py -v
uv run ruff check cad/agent/__init__.py cad/agent/tools.py cad/agent/mcp_server.py tests/test_agent_tools_mcp.py
```

`tests/test_agent_tools_mcp.py` MUST verify:
1. All 6 tools on `CadToolset` work end-to-end against a real `model.py` built with `OcctKernel`:
   - `build_and_verify` returns valid `BuildReport` + existing `contact_sheet.png`
   - `inspect_entities` filters planar/cylindrical faces and returns source provenance
   - `measure` returns accurate mass properties and pairwise `min_distance`/`interference`
   - `render_custom_view` produces a valid PNG file with section plane and highlighted entity
   - `export_step` writes a STEP file with verified roundtrip
   - `get_human_selection` returns `None` initially and returns the exact `SelectionContext` after `SelectionStore.set_selection(...)`
2. MCP server exposes the exact 6 tool names (`{"build_and_verify", "inspect_entities", "measure", "render_custom_view", "export_step", "get_human_selection"}`) and handles a real tool invocation (`get_human_selection` and `build_and_verify`) over the MCP protocol or server handler without errors.

## Out of Scope

- Do NOT implement the autonomous LLM edit-verify-fix loop (`cad/agent/loop.py` is `T009`).
- Do NOT implement the FastAPI server (`T010`) or CLI (`T014`).
