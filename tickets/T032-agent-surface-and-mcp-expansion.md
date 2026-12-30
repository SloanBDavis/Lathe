# T032: Agent Surface Refresh, Multimodal Image Inputs & MCP Tool Expansion

**Dependencies:** T030, T031 (documents T030's logged fallbacks & T031's feature-tagged selectors and exposes them across the agent loop and MCP server)

## Scope

Close the DSL-to-Agent discoverability gap so both Lathe's built-in `AgentLoop` and external MCP clients (Claude Code, Codex, Antigravity, etc.) can discover all capabilities delivered in T015–T031 and start directly from engineering drawings or reference images:

1. **Refresh `_DSL_CHEAT_SHEET` & `_SYSTEM_PROMPT` (`cad/agent/loop.py`)**:
   - Update `_DSL_CHEAT_SHEET` to accurately and concisely cover the full `cad.dsl` surface added in T015–T026 + T030–T031 (every symbol verified against `cad/dsl/__init__.py`):
     - **Parameters**: `Param(default, min, max, unit=...)` and enum configurations `Param("open", choices=("open", "fist"))`.
     - **Primitives & 2D Sketches**: `Part.box`, `cylinder`, `cone`, `sphere`, `torus`, `wedge`; `Sketch` helpers (`rect`, `rounded_rect`, `regular_polygon`, `circle`, `ellipse`, `bezier`, `spline`, `slot`, `polygon_hole`, `circle_hole`, `slot_hole`, `mirror`, `offset`, `Sketch.from_dxf`).
     - **3D Curves, Helices, Sweeps & Lofts**: `Wire3D` (`line_to`, `arc_to`, `circle`, `ellipse`, `spline`, `bezier`, `helix`), `Part.sweep` (`mode`, `binormal`, `aux_spine`, `scale_law`, `transition`), `Part.loft` (`guides`, `continuity`, `start_vertex`/`end_vertex`).
     - **Standard Mechanical Features**: `Part.hole`, `counterbore_hole`, `countersink_hole`, `metric_clearance_hole`, `metric_tapped_hole`, `Part.thread` (ISO 68-1 3D threads), `Part.rib`, `pattern_grid`, `pattern_linear`, `pattern_circular`.
     - **Advanced Dress-Up, Booleans, Healing & Defeaturing**: `fillet` (`fillet_shape`, `allow_radius_fallback=False`), `fillet_variable`, `chamfer` (`ref_face`), `chamfer_angle`, `shell` (`join`, `tolerance`), `offset_3d`, `thicken`, `draft`, `extrude(..., draft_angle_deg=...)`; fuzzy booleans (`fuzzy_tol`, `glue`, `simplify`), `split`, `section`, `imprint`, `wrap_cylinder`, `emboss_cylinder`, `heal`, `defeature`.
     - **Freeform NURBS Surfaces**: `Surface.bspline`, `interpolate`, `bezier`, `coons`, `filling`, `planar`, `ruled`, `extrude`, `revolve`, `sew`, `sew_to_solid`, `thicken`.
     - **Geometric & Adjacency Queries**: `principal_inertia`, `classify_point`/`contains_point`, `closest_point`, `eval_face`, `eval_edge`, `adjacent_faces`, `edges_of_face`, `faces_of_edge`, `tangent_edges`, `EdgeSelector.tangent_chain`.
     - **Persistent Feature Identity & Selectors (T031)**: `with feature("name", tags=...)`, `with tag("name")`, `part.tag(...)`, `part.faces(feature=..., tag=...)`, `part.edges(feature=..., tag=...)`, `.from_feature(...)`, `.tagged(...)`, `.between_features(...)`.
     - **Logged Fallbacks & Diagnostics (T030)**: note that `BuildReport.fallbacks` records any automatic recovery and failed fillets report `max_feasible_radius`.
     - **Assemblies, Kinematics & Poses**: `Assembly`, `Joint`, `add_fixed_joint`/`add_revolute_joint`/`add_prismatic_joint`/`add_cylindrical_joint`/`add_ball_joint`, `define_pose`, `solve_pose`, `verify_poses`, `expect_poses_valid`, `expect_min_clearance`, `group=...`.
     - **Materials & BOM**: `AL_6061`, `AL_7075`, `STEEL_304`, `STEEL_4140`, `TI_6AL4V`, `BRASS_C360`, `TPU_95A`, `PLA`, `PETG`, `ABS`, `DELRIN_POM`, `NYLON_PA12`, `Material`, `Part.with_material`, `Part.mass_g`, `Assembly.mass_properties`, `Assembly.bom`.
     - **2D HLR Drawings & Multi-Format Interop**: `project_hlr`, `export_svg`, `export_dxf`, `export_step(schema="AP242DIS")`, `export_iges`, `export_brep`, `export_stl`, `export_gltf`, `import_step`/`import_iges`/`import_brep`/`import_stl`, `Part.with_mesh_quality`.
   - Surface `report.fallbacks` in `_format_build_diagnostics()` and `_summarize_report_for_critic()` so the loop diagnoses fallbacks cleanly.
2. **Multimodal Reference Image / Drawing Inputs (`cad/agent/llm.py`, `cad/agent/loop.py`, `cad/cli.py`)**:
   - Add `encode_image_content_part(image_path: Path) -> dict[str, Any]` in `cad/agent/llm.py` validating `.png`/`.jpg`/`.jpeg`/`.webp` files and producing OpenAI-compatible `{"type": "image_url", "image_url": {"url": "data:<mime>;base64,<b64>"}}` parts.
   - Add optional `reference_images: Sequence[Path | str] | None = None` parameter to `AgentLoop.run()` and `AgentLoop.run_edit()` (default `None`, 100% backward compatible).
   - When `reference_images` is non-empty, send a multimodal initial user message (`[{"type": "text", "text": initial_text}, ...image_parts]`) to `llm.generate_model_edit()`. Also accept `.svg` reference files gracefully by attaching a concise text note (dimensions/path) or skipping binary image encoding without crashing.
   - Add repeatable `--image PATH` flag on `cad agent` in `cad/cli.py` forwarding `reference_images=args.image or None` to `loop.run()`.
3. **Expand `CadToolset` & MCP Server from 6 to 12 Tools (`cad/agent/tools.py`, `cad/agent/mcp_server.py`, `cad/runtime/sandbox.py`, `cad/runtime/_worker.py`)**:
   - Keep all 6 existing tools (`build_and_verify`, `inspect_entities`, `measure`, `render_custom_view`, `export_step`, `get_human_selection`) 100% backward compatible, and extend `_EntityFilter` in `inspect_entities` with optional `feature: str | None = None` and `tag: str | None = None` filters (consuming T031 metadata).
   - Add 6 new high-value tools to `CadToolset` and register all 12 in `create_mcp_server()`:
     1. `export_drawing(output_path, view=None, include_hidden=True, section_plane=None, title="", path=None, kernel=None, params_override=None, timeout_s=None)` → exports HLR SVG/DXF technical drawing via `export_model_drawing`.
     2. `export_format(output_path, fmt="auto", schema=None, ascii_mode=False, linear_deflection=None, angular_deflection=None, relative=False, path=None, kernel=None, params_override=None, timeout_s=None)` → exports STEP/IGES/BREP/STL/OBJ/GLB/glTF via `export_model`.
     3. `inspect_bom(format="json", path=None, kernel=None, params_override=None, timeout_s=None)` → returns BOM items, total parts/mass, optional CSV, and parallel-axis `mass_properties` via `inspect_model_bom`.
     4. `verify_poses(poses=None, min_clearance=0.0, exclude_adjacent=True, overlap_tol=1e-3, path=None, kernel=None, params_override=None, timeout_s=None)` → runs `assembly.verify_poses(...)` in `_worker.py` (`action="verify_poses"`) and returns per-pose pass/fail, joint values, interferences, and clearance violations.
     5. `query_geometry(body, query, point=None, points=None, face_id=None, edge_id=None, u_norm=0.5, v_norm=0.5, t_norm=0.5, tol=1e-6, angle_tol_deg=1.0, path=None, kernel=None, params_override=None, timeout_s=None)` → dispatches T024 geometric/topology queries (`principal_inertia`, `classify_point`, `classify_points`, `closest_point`, `eval_face`, `eval_edge`, `adjacent_faces`, `face_edges`, `edge_faces`, `tangent_edges`) in `_worker.py` (`action="query_geometry"`).
     6. `inspect_step(step_path, kernel=None, timeout_s=None)` → imports an external STEP file in `_worker.py` (`action="inspect_step"`) via `kernel.import_step_metadata()` and returns part names, colors, materials, densities, group paths, bboxes, volumes, face/edge counts, and cylindrical hole summaries (with workspace-scoped path safety).
   - Enforce workspace-safe output path validation on all writing tools (`export_drawing`, `export_format`) so MCP callers cannot overwrite `model.py` or escape the workspace.
   - Update `evals/backends.py` (`LatheAgentBackend`, if present from T028) or keep `AgentLoop.run(..., reference_images=...)` cleanly callable from `evals/backends.py` and `cad agent --image`.

## Files to Create / Modify

- `cad/agent/llm.py` (modify — add `encode_image_content_part()` and ensure `ScriptedLLMClient` handles multimodal list content cleanly)
- `cad/agent/loop.py` (modify — refresh `_DSL_CHEAT_SHEET` & `_SYSTEM_PROMPT`, add `reference_images` support in `AgentLoop.run()` / `run_edit()`, surface `report.fallbacks` in diagnostics & critic summary)
- `cad/runtime/_worker.py` (modify — add `"verify_poses"`, `"query_geometry"`, and `"inspect_step"` actions)
- `cad/runtime/sandbox.py` (modify — add `inspect_model_bom()`, `verify_model_poses()`, `query_model_geometry()`, `inspect_step_file()`)
- `cad/agent/tools.py` (modify — add `feature`/`tag` to `_EntityFilter`; add `export_drawing`, `export_format`, `inspect_bom`, `verify_poses`, `query_geometry`, `inspect_step` methods on `CadToolset`)
- `cad/agent/mcp_server.py` (modify — register all 12 `CadToolset` methods on the MCP `Server`)
- `cad/cli.py` (modify — add repeatable `--image` option on `cad agent`, update `cad mcp` help text)
- `tests/test_agent_surface_and_mcp.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/agent/loop.py`
```python
class AgentLoop:
    def run(
        self,
        model_path: Path,
        brief: str,
        selection: SelectionContext | None = None,
        *,
        kernel: str | None = None,
        reference_images: Sequence[Path | str] | None = None,
    ) -> AgentRunResult: ...

    def run_edit(
        self,
        model_path: Path,
        prompt: str,
        selection: SelectionContext | None = None,
        kernel: str = "occt",
        reference_images: Sequence[Path | str] | None = None,
    ) -> dict[str, Any]: ...
```

### 2. `cad/agent/tools.py` (6 new methods on `CadToolset`)
```python
GeometryQueryKind = Literal[
    "principal_inertia",
    "classify_point",
    "classify_points",
    "closest_point",
    "eval_face",
    "eval_edge",
    "adjacent_faces",
    "face_edges",
    "edge_faces",
    "tangent_edges",
]

class CadToolset:
    def export_drawing(
        self,
        output_path: str,
        view: str | None = None,
        include_hidden: bool = True,
        section_plane: dict[str, Any] | None = None,
        title: str = "",
        path: str | None = None,
        kernel: str | None = None,
        params_override: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]: ...

    def export_format(
        self,
        output_path: str,
        fmt: Literal["auto", "step", "iges", "brep", "stl", "obj", "glb", "gltf"] = "auto",
        schema: Literal["AP242DIS", "AP214CD", "AP203"] | None = None,
        ascii_mode: bool = False,
        linear_deflection: float | None = None,
        angular_deflection: float | None = None,
        relative: bool = False,
        path: str | None = None,
        kernel: str | None = None,
        params_override: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]: ...

    def inspect_bom(
        self,
        format: Literal["json", "csv"] = "json",
        path: str | None = None,
        kernel: str | None = None,
        params_override: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]: ...

    def verify_poses(
        self,
        poses: list[str] | dict[str, dict[str, Any]] | None = None,
        min_clearance: float = 0.0,
        exclude_adjacent: bool = True,
        overlap_tol: float = 1e-3,
        path: str | None = None,
        kernel: str | None = None,
        params_override: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]: ...

    def query_geometry(
        self,
        body: str,
        query: GeometryQueryKind,
        point: tuple[float, float, float] | None = None,
        points: list[tuple[float, float, float]] | None = None,
        face_id: int | None = None,
        edge_id: int | None = None,
        u_norm: float = 0.5,
        v_norm: float = 0.5,
        t_norm: float = 0.5,
        tol: float = 1e-6,
        angle_tol_deg: float = 1.0,
        path: str | None = None,
        kernel: str | None = None,
        params_override: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]: ...

    def inspect_step(
        self,
        step_path: str,
        kernel: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]: ...
```

### 3. `cad/cli.py`
```bash
cad agent model.py --prompt "Recreate the bracket from the attached orthographic drawing" --image drawing.png
```

## Concrete Test Cases Required

1. **`tests/test_agent_surface_and_mcp.py`**:
   - **Cheat sheet completeness test**: assert `_DSL_CHEAT_SHEET` and `_SYSTEM_PROMPT` document key symbols across all T015–T031 domains (`Joint`, `define_pose`, `verify_poses`, `expect_min_clearance`, `AL_6061`, `with_material`, `bom`, `metric_clearance_hole`, `Part.thread`, `Wire3D`, `helix`, `Surface`, `sew_to_solid`, `fillet_variable`, `chamfer_angle`, `offset_3d`, `thicken`, `fuzzy_tol`, `split`, `section`, `heal`, `defeature`, `principal_inertia`, `classify_point`, `export_svg`, `export_dxf`, `export_stl`, `with_mesh_quality`, `from_feature`, `tagged`, `between_features`, `allow_radius_fallback`).
   - **MCP tool discovery test**: call `list_tools` on `create_mcp_server()` and verify all **12 tools** are registered with valid JSON schemas and non-empty descriptions (`build_and_verify`, `inspect_entities`, `measure`, `render_custom_view`, `export_step`, `get_human_selection`, `export_drawing`, `export_format`, `inspect_bom`, `verify_poses`, `query_geometry`, `inspect_step`).
   - **Tool E2E tests (via `CadToolset` and MCP `call_tool`)**:
     - `export_drawing`: export 3-view SVG and top DXF of a filleted box; verify files exist and `edge_count > 0`.
     - `export_format`: export STL, BREP, and AP242 STEP; verify valid files and reject overwriting `model.py`.
     - `inspect_bom`: multi-material assembly with `AL_6061` and `STEEL_304`; verify exact quantities, materials, CSV output, and `mass_properties`.
     - `verify_poses`: articulated 2-link arm with `open` (valid) and `colliding` (failing) poses; verify structured per-pose results report pass/fail accurately.
     - `query_geometry`: test `principal_inertia`, `classify_point` (inside/outside), `closest_point`, `eval_face`, and `adjacent_faces` on a box/cylinder model.
     - `inspect_step`: export a colored, material-tagged 2-part AP242 STEP file, call `inspect_step()`, and verify recovered body names, colors, materials, volumes, bboxes, and hole summaries.
     - `inspect_entities` with `feature` and `tag` filters: verify T031 feature/tag filtering works through `CadToolset`.
   - **Multimodal reference image prompt tests**:
     - Run `AgentLoop.run(..., reference_images=[drawing_png])` with `ScriptedLLMClient`; verify the first user message sent to `generate_model_edit` is a multimodal content list containing both the engineering brief text and a valid `data:image/png;base64,...` `image_url` block.
     - Verify `AgentLoop.run()` with a missing or unsupported reference image raises a clear `ValueError`/`FileNotFoundError` before invoking the LLM.
     - Verify `cad agent model.py --prompt ... --image drawing.png` parses `--image` cleanly (repeatable) and forwards `reference_images` to `AgentLoop.run`.
   - **Fallback diagnostics surfacing**: verify `_format_build_diagnostics()` and `_summarize_report_for_critic()` include `report.fallbacks` when present.

## Acceptance Criteria & Verification Commands

```bash
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen pytest tests/test_agent_surface_and_mcp.py tests/test_agent_loop.py tests/test_agent_tools_mcp.py tests/test_cli_e2e.py -v
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen ruff check cad/agent/ cad/runtime/_worker.py cad/runtime/sandbox.py cad/cli.py tests/test_agent_surface_and_mcp.py
```

## Out of Scope

- Do NOT modify `evals/cases/` or `cad/kernel/` geometry math in this ticket.
- Do NOT touch `reference/partbench`.
