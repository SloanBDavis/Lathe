# T004: Runtime Schemas, GLB/PickMap Artifacts & Headless Renderer

**Dependencies:** T001

## Scope

Implement the data contracts, binary mesh + pick-map artifact writers, content-hash cache manager, and deterministic headless multi-view PNG renderer under `cad/runtime/`. This ticket builds purely on `cad/kernel/protocol.py` (`Tessellation`, `EntityDescriptor`, `BBox`, `MassProperties`, `ValidationResult`, `Interference`) so it can execute in parallel with kernel backends and unlock the Three.js browser viewer (`T006`) immediately.

## Files to Create / Modify

- `cad/runtime/__init__.py` (create)
- `cad/runtime/models.py` (create)
- `cad/runtime/artifacts.py` (create)
- `cad/runtime/renderer.py` (create)
- `tests/test_runtime_artifacts.py` (create)
- `tests/test_renderer.py` (create)

## Concrete Interfaces & APIs

### `cad/runtime/models.py`
Pydantic v2 models (all JSON-serializable with `.model_dump()` / `.model_validate()`):
- `Vec3Model = tuple[float, float, float]`
- `BBoxModel(min_pt: Vec3Model, max_pt: Vec3Model)`
- `EntitySummary(id: int, kind: str, geom_type: str, bbox: BBoxModel, centroid: Vec3Model, area_or_length: float, normal_or_axis: Vec3Model | None = None, radius: float | None = None, signature: str = "", provenance: str | None = None)`
- `BodyReport(name: str, valid: bool, is_closed_manifold: bool, solid_count: int, issues: list[str], bbox: BBoxModel, volume: float, surface_area: float, center_of_mass: Vec3Model, inertia_tensor: list[list[float]], face_count: int, edge_count: int, hole_summary: list[dict[str, Any]] = [])`
- `InterferenceReport(part_a: str, part_b: str, overlap_volume: float, min_distance: float)`
- `AssertionResult(name: str, passed: bool, message: str, actual: Any = None, expected: Any = None)`
- `SweepSampleReport(label: str, params: dict[str, Any], ok: bool, error: str | None = None, total_volume: float | None = None, valid: bool = False)`
- `SweepReport(ran: bool, passed: bool, samples: list[SweepSampleReport] = [])`
- `BuildStageError(stage: int, code: str, message: str, line: int | None = None, op: str | None = None, traceback: str | None = None)`
- `BuildReport`:
  - `ok: bool`
  - `stage_reached: int` (0, 1, 2, or 3)
  - `kernel: str`
  - `model_path: str`
  - `content_hash: str`
  - `build_time_ms: float`
  - `params_values: dict[str, Any]`
  - `params_schema: dict[str, Any]` (JSON Schema for UI `ParamPanel`)
  - `bodies: list[BodyReport]`
  - `interferences: list[InterferenceReport]`
  - `assertions: list[AssertionResult]`
  - `sweep: SweepReport | None = None`
  - `artifacts: dict[str, str]` (keys: `"glb"`, `"pick_map"`, `"contact_sheet"`, `"report"`)
  - `errors: list[BuildStageError] = []`
- `PickMapBody(name: str, mesh_index: int, face_tri_ranges: list[list[int]], edge_seg_ranges: list[list[int]], edge_positions: list[float], faces: list[EntitySummary], edges: list[EntitySummary])`
- `PickMap(version: str = "1.0", content_hash: str, bodies: list[PickMapBody])`
- `SelectionContext(body: str, kind: Literal["face", "edge"], entity_id: int, face_signature: str, geom_type: str, radius: float | None = None, area_or_length: float = 0.0, centroid: Vec3Model = (0.0, 0.0, 0.0), normal_or_axis: Vec3Model | None = None, hit_point: Vec3Model = (0.0, 0.0, 0.0), provenance: str | None = None, timestamp: str = "")`
- `CameraSpec(position: Vec3Model | None = None, target: Vec3Model | None = None, up: Vec3Model = (0.0, 0.0, 1.0), preset: Literal["iso", "iso_back", "front", "back", "top", "bottom", "left", "right"] | None = None, zoom: float = 1.0)`
- `SectionPlaneSpec(origin: Vec3Model, normal: Vec3Model)`

### `cad/runtime/artifacts.py`
- `compute_content_hash(model_source: str, params_override: dict[str, Any] | None, kernel_name: str, extra_files: Mapping[str, bytes] | None = None) -> str`: deterministic 16-char sha256 hex digest.
- `class CacheManager(root: Path)`:
  - Defaults to `<workspace>/.cad-cache/`.
  - `entry_dir(content_hash: str) -> Path` (creates directory on demand).
  - `has_valid_build(content_hash: str) -> bool` (checks `build_report.json` & `model.glb` exist).
  - `load_report(content_hash: str) -> BuildReport | None`.
  - `save_report(content_hash: str, report: BuildReport) -> Path`.
- `write_glb(bodies: Sequence[tuple[str, Tessellation, tuple[float, float, float] | None]], output_path: Path) -> Path`:
  - Exports a valid binary glTF 2.0 (`.glb`) containing one named mesh/node per body in the exact order of `bodies` (preserving triangle order verbatim so `face_tri_ranges` indices match glTF triangle indices 1:1 — MUST NOT reorder or weld/drop triangles!).
  - Supports per-body RGBA base color factor (with sensible default industrial slate/steel palette).
- `write_pick_map(bodies: Sequence[tuple[str, Tessellation, Mapping[int, str]]], content_hash: str, output_path: Path) -> PickMap`:
  - Writes compact `pick_map.json` pairing `mesh_index`, `face_tri_ranges`, `edge_seg_ranges`, flattened `edge_positions`, and `faces`/`edges` `EntitySummary` entries enriched with source-line `provenance`.

### `cad/runtime/renderer.py`
- `render_contact_sheet(bodies: Sequence[tuple[str, Tessellation, tuple[float, float, float] | None]], output_path: Path, title: str = "", width: int = 1800, height: int = 1200) -> Path`:
  - Renders a deterministic **6-view (3x2 grid) PNG contact sheet**:
    1. Isometric Front-Right (`iso`)
    2. Isometric Back-Left (`iso_back`)
    3. Front (`-Y` looking `+Y`, Z-up)
    4. Top (`+Z` looking `-Z`)
    5. Right (`+X` looking `-X`)
    6. Cross-section / exploded view (clips triangles by a central section plane when single solid, or slightly explodes multi-body assemblies along centroid offsets).
  - Each view displays shaded geometry, crisp dark B-Rep crease edges from `edge_positions`, an XYZ orientation triad, view label, and overall bounding box dimensions (`Dx × Dy × Dz mm`).
  - Rendering strategy: attempts PyVista/VTK offscreen rendering if a working headless OpenGL/EGL/OSMesa context is available, and automatically falls back to a fast, deterministic pure-NumPy + Pillow z-buffered triangle rasterizer with Phong/Lambert shading and Bresenham/anti-aliased B-Rep edge polylines so it is 100% reliable on headless Linux without GPU or OSMesa.
- `render_custom_view(bodies: Sequence[tuple[str, Tessellation, tuple[float, float, float] | None]], output_path: Path, camera: CameraSpec, section_plane: SectionPlaneSpec | None = None, highlight_entities: Sequence[tuple[str, int]] | None = None, width: int = 960, height: int = 720) -> Path`:
  - Renders a single focused PNG view with optional section-plane clipping and bright accent highlighting of specified `(body_name, face_or_edge_id)` entities.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_runtime_artifacts.py tests/test_renderer.py -v
uv run ruff check cad/runtime/models.py cad/runtime/artifacts.py cad/runtime/renderer.py tests/test_runtime_artifacts.py tests/test_renderer.py
```

Tests MUST verify:
1. `BuildReport`, `PickMap`, `SelectionContext` roundtrip cleanly through JSON serialization and schema validation.
2. `write_glb` produces a valid binary glTF 2.0 file readable by `trimesh.load` whose triangle count and ordering match `Tessellation.indices` exactly (1:1 correspondence with `face_tri_ranges`).
3. `render_contact_sheet` and `render_custom_view` (including `section_plane` and `highlight_entities`) produce non-blank PNG images (`PIL.Image.open(...)`) with expected dimensions and distinct non-background pixel coverage (>2% foreground pixels) on this headless Linux box without requiring an X display.

## Out of Scope

- Do NOT implement subprocess script execution (`cad/runtime/sandbox.py` is `T007`).
- Do NOT implement kernel backends, DSL, viewer, agent, or server.
