# T002: Native OCCT Kernel Backend (`OcctKernel`)

**Dependencies:** T001

## Scope

Implement the full native Open CASCADE Technology (`OCP` via `cadquery-ocp`) backend in `cad/kernel/occt.py` conforming completely to the `Kernel` protocol defined in `cad/kernel/protocol.py`. Every geometry operation, topology query, mass/interference calculation, tessellation with exact face/edge pick maps, XCAF STEP AP214/AP242 import/export, and `last_face_history()` provenance tracking must work natively in 64-bit Python with normalized `KernelError` handling.

## Files to Create / Modify

- `cad/kernel/occt.py` (create)
- `tests/test_kernel_occt.py` (create)

## Concrete Interfaces & APIs

### `cad/kernel/occt.py`
`class OcctKernel`:
- Manages an internal integer handle arena (`_shapes`, `_faces`, `_edges`, `_wires`, monotonic `_next_id`) plus reverse lookup maps for mapping OCCT `TopoDS_Shape` (`IsSame`) back to opaque `FaceId`/`EdgeId` handles.
- `capabilities() -> KernelCapabilities`:
  - `name="occt"`, `version=<detected OCP/OCCT version>`, `variable_fillet=True`, `draft=True`, `loft_with_guides=False`, `op_history=True`, `step_assembly_io=True`, `usd_brep_native=False`.
- `close() -> None`: clears all handle arenas and internal history maps.
- **2D Construction:**
  - `make_wire(curves, plane) -> WireId`: transforms local 2D `Line2D`, `Arc2D`, `Circle2D`, `Spline2D` onto `plane` (`gp_Ax3` constructed from `origin`, `normal`, `x_dir`), builds edges via `BRepBuilderAPI_MakeEdge` / `GC_MakeArcOfCircle` / `GeomAPI_PointsToBSpline`, stitches via `BRepBuilderAPI_MakeWire`. Raises `KernelError("INVALID_INPUT", "make_wire", ...)` on degenerate/disconnected input.
  - `make_face(outer, holes=()) -> FaceId`: builds planar face via `BRepBuilderAPI_MakeFace` and adds hole wires with reversed orientation as needed so normal aligns with outer wire / positive area.
- **3D Primitives & Features:**
  - `make_box(dx, dy, dz, plane) -> ShapeId`: centered on `plane` XY or starting at `(0,0,0)`? Standard convention: box spans `[0, dx] x [0, dy] x [0, dz]` in `plane` local frame (matching `BRepPrimAPI_MakeBox(gp_Ax2, dx, dy, dz)` — document clearly in docstring and align with `tests/kernel_conformance.py`). Validate `dx, dy, dz > 0`.
  - `make_cylinder(radius, height, plane) -> ShapeId`: base centered at `plane.origin`, extends along `+plane.normal` for `height`.
  - `make_cone(r1, r2, height, plane) -> ShapeId`: base radius `r1` at `plane.origin`, top radius `r2` at `height` along `+plane.normal`.
  - `make_sphere(radius, center) -> ShapeId`: centered at `center`.
  - `extrude(face, distance, symmetric=False) -> ShapeId`: extrudes along face normal via `BRepPrimAPI_MakePrism`; if `symmetric=True`, translates `-distance/2` and extrudes `+distance`.
  - `revolve(face, axis_origin, axis_dir, angle_rad) -> ShapeId`: `BRepPrimAPI_MakeRevol` around `gp_Ax1`.
  - `sweep(profile, path) -> ShapeId`: `BRepOffsetAPI_MakePipeShell` or `BRepOffsetAPI_MakePipe` producing a solid (`IsSolid=True`).
  - `loft(profiles, ruled=False) -> ShapeId`: `BRepOffsetAPI_ThruSections(isSolid=True, ruled=ruled)` accepting `WireId` or `FaceId` (extracting outer wire from `FaceId`).
- **Booleans, Modifiers & Transforms:**
  - `boolean(op, target, tools) -> ShapeId`: `BRepAlgoAPI_Fuse` (`union`), `BRepAlgoAPI_Cut` (`cut`), `BRepAlgoAPI_Common` (`intersect`). Records face history from `Modified()`/`Generated()`. Raises `KernelError("BOOLEAN_FAILED", ...)` if not done or empty result.
  - `fillet(shape, edges, radius) -> ShapeId`: `BRepFilletAPI_MakeFillet` on specified `EdgeId`s. Raises `KernelError("FILLET_FAILED", ...)` on failure.
  - `chamfer(shape, edges, d1, d2=None) -> ShapeId`: `BRepFilletAPI_MakeChamfer` (symmetric `d1` if `d2 is None`, asymmetric `d1, d2` otherwise).
  - `shell(shape, open_faces, thickness) -> ShapeId`: `BRepOffsetAPI_MakeThickSolid.MakeThickSolidByJoin` with negative thickness (inward wall) or signed thickness convention documented consistently (`thickness > 0` offsets inward by `-abs(thickness)` if open faces exist, or documented signed convention — make `thickness > 0` produce an inward hollow shell of wall thickness `thickness` mm so `volume < original_volume`). Raises `KernelError("SHELL_FAILED", ...)` on failure.
  - `draft(shape, faces, pull_dir, angle_rad, neutral_plane) -> ShapeId`: `BRepOffsetAPI_DraftAngle`.
  - `transform(shape, matrix) -> ShapeId`: applies rigid `Mat4` via `gp_Trsf` + `BRepBuilderAPI_Transform(shape, trsf, copy=True)`.
  - `mirror(shape, plane) -> ShapeId`: `gp_Trsf.SetMirror(gp_Ax2)` + `BRepBuilderAPI_Transform`.
- **Topology & Engineering Queries:**
  - `entities(shape, kind) -> list[EntityDescriptor]`: iterates unique sub-shapes via `TopExp.MapShapes_s`, registers handles in arena, classifies `GeomAbs_SurfaceType`/`GeomAbs_CurveType` into normalized `geom_type`, extracts centroid, area/length (`BRepGProp`), unit normal/axis, radius (for cylinder/cone/sphere/torus/circle), bbox, and `compute_entity_signature(...)`.
  - `validate(shape) -> ValidationResult`: runs `BRepCheck_Analyzer`, counts solids, verifies closed manifold shells (`BRep_Tool.IsClosed_s` / edge-face adjacency check), returns structured `issues`.
  - `bounding_box(shape) -> BBox`: exact bbox via `BRepBndLib.AddOptimal_s` (fallback `Add_s`).
  - `mass_properties(shape) -> MassProperties`: `BRepGProp.VolumeProperties_s` & `SurfaceProperties_s` returning volume, surface area, center of mass, and 3x3 inertia tensor.
  - `min_distance(a, b) -> DistanceResult`: `BRepExtrema_DistShapeShape`.
  - `interference(parts, clearance_tol=0.0) -> list[Interference]`: pairwise bbox pre-filter, `BRepExtrema_DistShapeShape` for `min_distance`, and `BRepAlgoAPI_Common` volume check when `min_distance <= clearance_tol` (returns pairs where `overlap_volume > 1e-6` or `min_distance < clearance_tol`).
- **Tessellation & Exchange:**
  - `tessellate(shape, linear_deflection=0.05, angular_deflection=0.25) -> Tessellation`: runs `BRepMesh_IncrementalMesh`, extracts per-face triangulations with outward-oriented vertex normals (`TopAbs_REVERSED` handled properly!) and populates `face_tri_ranges`, extracts edge polylines into `edge_positions` (`(E, 3)` line-list pairs) and populates `edge_seg_ranges`, and attaches matching `faces` and `edges` `EntityDescriptor` tuples.
  - `import_step(path) -> dict[str, ShapeId]`: reads STEP AP214/AP242 via `STEPCAFControl_Reader` (XCAF document preserving part/solid names) with fallback to `STEPControl_Reader`; splits into named solids/compounds. Raises `KernelError("IO_ERROR", ...)` on missing/corrupt files.
  - `export_step(parts, path) -> None`: writes named transformed parts via `STEPCAFControl_Writer` (XCAF, mm units, AP214/AP242) and ensures parent directories exist.
- **Provenance:**
  - `last_face_history() -> Mapping[FaceId, tuple[FaceId, ...]] | None`: returns `{new_face_id: source_face_ids}` populated by boolean/fillet/chamfer/shell/draft/transform/extrude operations.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_kernel_occt.py -v
uv run python -c "
from cad.kernel import get_kernel
from cad.kernel.protocol import Plane
k = get_kernel('occt')
s = k.make_box(20, 10, 5, Plane.xy())
assert k.validate(s).valid
assert abs(k.mass_properties(s).volume - 1000.0) < 1e-3
t = k.tessellate(s)
assert len(t.faces) == 6 and t.face_tri_ranges.shape == (6, 2)
assert int(t.face_tri_ranges[:, 1].sum()) == len(t.indices)
k.close()
"
uv run ruff check cad/kernel/occt.py tests/test_kernel_occt.py
```

`tests/test_kernel_occt.py` MUST:
1. Run and pass the entire `tests/kernel_conformance.py` suite on `OcctKernel`.
2. Explicitly test `fillet`, `chamfer`, `shell`, `draft`, `loft`, `sweep`, `last_face_history()`, and multi-part `export_step` + `import_step` roundtrip preserving part names and volumes within 0.1%.
3. Explicitly test normalized `KernelError` codes (`INVALID_INPUT`, `FILLET_FAILED`, `IO_ERROR`).

## Out of Scope

- Do NOT modify `cad/kernel/protocol.py` or `cad/kernel/__init__.py`.
- Do NOT implement `ManifoldKernel`, DSL, runtime, viewer, or evals.
