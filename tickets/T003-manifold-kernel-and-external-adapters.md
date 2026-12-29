# T003: Second Swappable Kernel (`ManifoldKernel`) & External Adapters

**Dependencies:** T001

## Scope

Validate true kernel swappability on Linux without proprietary licenses by implementing:
1. **`ManifoldKernel`** (`cad/kernel/manifold.py`): a complete, runnable, native C++/Python second kernel backend built on `manifold3d` + `numpy` + `trimesh` that implements the `Kernel` protocol and passes the shared `tests/kernel_conformance.py` suite, including exact face/edge region clustering for `EntityDescriptor` + `Tessellation` pick maps and pure-Python faceted STEP AP214 export/import (no dependency on `OCP`).
2. **External native backend adapters** (`cad/kernel/adapters.py`): clean, protocol-compliant adapters and binding documentation for **`SmlibKernel`** (NVIDIA USD BRep / `SmApiBrep`) and **`RustBrepKernel`** (next.BREP.io via `PyO3`), auto-detecting native bindings if present and raising structured `KernelError("UNSUPPORTED_OP", ...)` with actionable installation guidance when absent.

## Files to Create / Modify

- `cad/kernel/manifold.py` (create)
- `cad/kernel/adapters.py` (create)
- `tests/test_kernel_manifold.py` (create)

## Concrete Interfaces & APIs

### `cad/kernel/manifold.py`
`class ManifoldKernel`:
- Built exclusively on `manifold3d` (`manifold3d.Manifold`, `manifold3d.CrossSection`), `numpy`, and `trimesh` (MUST NOT import `OCP`).
- `capabilities() -> KernelCapabilities`:
  - `name="manifold"`, `version=manifold3d.__version__`, `variable_fillet=False`, `draft=True`, `loft_with_guides=False`, `op_history=False`, `step_assembly_io=True`, `usd_brep_native=False`.
- `close() -> None`: clears handle arena (`_shapes`, `_faces`, `_edges`, `_wires`).
- **2D Construction:**
  - `make_wire(curves, plane) -> WireId`: discretizes `Line2D`, `Arc2D`, `Circle2D`, `Spline2D` into ordered 2D polyline vertices (consistent CCW orientation for outer loops) and stores `(points_2d, plane, closed)`.
  - `make_face(outer, holes=()) -> FaceId`: creates a `manifold3d.CrossSection` from outer polygon + hole polygons (subtracting holes) with stored `Plane`.
- **3D Primitives & Features:**
  - `make_box(dx, dy, dz, plane) -> ShapeId`: `Manifold.cube([dx, dy, dz], center=False)` transformed onto `plane`.
  - `make_cylinder(radius, height, plane) -> ShapeId`: `Manifold.cylinder(height, radius, radius, circular_segments=64)` transformed onto `plane`.
  - `make_cone(r1, r2, height, plane) -> ShapeId`: `Manifold.cylinder(height, r1, r2, circular_segments=64)` transformed onto `plane`.
  - `make_sphere(radius, center) -> ShapeId`: `Manifold.sphere(radius, circular_segments=48)` translated to `center`.
  - `extrude(face, distance, symmetric=False) -> ShapeId`: `Manifold.extrude(cross_section, distance)` transformed onto face plane (shifted by `-distance/2` if `symmetric=True`).
  - `revolve(face, axis_origin, axis_dir, angle_rad) -> ShapeId`: transforms 2D profile into axis radial-axial plane and invokes `Manifold.revolve(..., circular_segments=64, revolve_degrees=math.degrees(angle_rad))`, transformed back to world frame.
  - `loft(profiles, ruled=False) -> ShapeId`: resamples each profile polygon to uniform vertex count and builds a watertight stitched closed mesh (`Manifold.from_mesh(...)` with bottom/top caps).
  - `sweep(profile, path) -> ShapeId`: sweeps 2D profile along 3D sampled path using parallel-transport (Bishop) frames to build a watertight `Manifold`.
- **Booleans, Modifiers & Transforms:**
  - `boolean(op, target, tools) -> ShapeId`: `Manifold.batch_boolean` (`union` -> Add, `cut` -> Subtract, `intersect` -> Intersect). Raises `KernelError("BOOLEAN_FAILED", ...)` on empty/error result.
  - `transform(shape, matrix) -> ShapeId`: applies 3x4 affine portion of `Mat4` via `Manifold.transform`.
  - `mirror(shape, plane) -> ShapeId`: reflects across `plane` normal and corrects orientation (`Manifold.mirror` / matrix transform).
  - `chamfer(shape, edges, d1, d2=None) -> ShapeId`: clips specified sharp edges using boolean cutting half-space wedges along the edge bisector (or raises `KernelError("FILLET_FAILED", ...)` if invalid).
  - `fillet(shape, edges, radius) -> ShapeId`: approximates edge blend along planar/sharp edges via multi-segment tangent bevel/cylinder trim or clean boolean blend for planar-adjacent edges (or raises `KernelError("UNSUPPORTED_OP", ...)` / `KernelError("FILLET_FAILED", ...)` cleanly when edge geometry cannot be blended).
  - `shell(shape, open_faces, thickness) -> ShapeId`: inward face-offset boolean subtraction (using face-normal offset planes / shrunk interior copy cut from outer solid) removing `open_faces`.
  - `draft(shape, faces, pull_dir, angle_rad, neutral_plane) -> ShapeId`: tilts vertices belonging to selected side faces around their projection on `neutral_plane` by `tan(angle_rad)` along outward normal while preserving watertightness.
- **Topology, Pick-Map Clustering & Queries:**
  - Clusters mesh triangles into logical B-Rep-like faces by coplanar/smooth-normal connectivity (angle threshold ~15°), classifying planar vs cylindrical/spherical/freeform faces and computing crease edges between distinct face clusters.
  - `entities(shape, kind) -> list[EntityDescriptor]`: returns stable clustered `face`, `edge`, `solid`, `vertex` descriptors with `compute_entity_signature(...)`.
  - `validate(shape) -> ValidationResult`: checks `shape.status() == Error.NoError`, `volume > 0`, `num_tri() > 0`, watertightness, and connected component solid count via `shape.decompose()`.
  - `bounding_box(shape) -> BBox`, `mass_properties(shape) -> MassProperties` (using `trimesh.Trimesh` / `shape.volume()`, `shape.surface_area()`, exact triangle-mesh center of mass & inertia tensor).
  - `min_distance(a, b) -> DistanceResult`: exact surface-to-surface closest point using `trimesh.proximity` / sampled triangle proximity (returning `0.0` when overlapping).
  - `interference(parts, clearance_tol=0.0) -> list[Interference]`: exact `manifold3d` boolean intersection volume + `min_distance`.
  - `tessellate(shape, linear_deflection=0.05, angular_deflection=0.25) -> Tessellation`: packs triangles grouped by logical face cluster into `face_tri_ranges` and crease edge polylines into `edge_seg_ranges`.
  - `export_step(parts, path) -> None` & `import_step(path) -> dict[str, ShapeId]`: pure-Python ISO-10303-21 faceted B-Rep (`FACETED_BREP` / `CLOSED_SHELL` / `FACE_OUTER_BOUND` / `POLY_LOOP`) writer and reader so `ManifoldKernel` supports standalone STEP roundtrip with zero OCCT dependency.
  - `last_face_history() -> None` (since `op_history=False`; DSL falls back to signature diffing automatically).

### `cad/kernel/adapters.py`
- `class SmlibKernel`:
  - Attempts to import optional NVIDIA USD BRep / SMLib Python bindings (`smlib` / `pxr.UsdBrep`).
  - Implements full `Kernel` method signatures with documented mapping to `SmApiBrep` (matching `ARCHITECTURE.md` §3 table).
  - If native SDK is unavailable, `capabilities()` reports `name="smlib"`, `version="unavailable"`, `usd_brep_native=True`, and geometry methods raise `KernelError("UNSUPPORTED_OP", op, "NVIDIA USD BRep (SmApiBrep) native bindings not installed...")`.
- `class RustBrepKernel`:
  - Attempts to import optional `brep_kernel` PyO3 extension (`next.BREP.io`).
  - Implements full `Kernel` method signatures with documented mapping to `BREP_construction`, `BREP_boolean`, `BREP_blend`, `BREP_offset`, `BREP_topology`.
  - If native PyO3 module is unavailable, `capabilities()` reports `name="rust_brep"`, `version="unavailable"`, and geometry methods raise `KernelError("UNSUPPORTED_OP", op, "next.BREP.io PyO3 module 'brep_kernel' not installed...")`.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_kernel_manifold.py -v
uv run python -c "
from cad.kernel import get_kernel
from cad.kernel.protocol import Plane, KernelError
k = get_kernel('manifold')
a = k.make_box(20, 20, 10, Plane.xy())
b = k.make_cylinder(5, 10, Plane(origin=(10, 10, 0), normal=(0, 0, 1), x_dir=(1, 0, 0)))
c = k.boolean('cut', a, [b])
assert k.validate(c).valid
assert abs(k.mass_properties(c).volume - (4000 - 3.14159265 * 25 * 10)) < 25.0
t = k.tessellate(c)
assert int(t.face_tri_ranges[:, 1].sum()) == len(t.indices)
k.close()
for ext in ('smlib', 'rust_brep'):
    ek = get_kernel(ext)
    assert ek.capabilities().name == ext
"
uv run ruff check cad/kernel/manifold.py cad/kernel/adapters.py tests/test_kernel_manifold.py
```

`tests/test_kernel_manifold.py` MUST:
1. Run and pass the full `tests/kernel_conformance.py` suite on `ManifoldKernel`.
2. Verify `ManifoldKernel` never imports `OCP` (`assert "OCP" not in sys.modules` in an isolated test or static check).
3. Test `loft`, `sweep`, `chamfer`, `shell`, `draft`, and pure-Python faceted STEP roundtrip on `ManifoldKernel`.
4. Test `SmlibKernel` and `RustBrepKernel` instantiation via `get_kernel("smlib")` / `get_kernel("rust_brep")` and verify structured `KernelError("UNSUPPORTED_OP", ...)` behavior.

## Out of Scope

- Do NOT modify `cad/kernel/protocol.py`, `cad/kernel/__init__.py`, or `cad/kernel/occt.py`.
- Do NOT implement DSL, runtime, viewer, or evals.
