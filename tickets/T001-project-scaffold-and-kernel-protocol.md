# T001: Project Scaffold, Kernel Protocol & Conformance Suite

**Dependencies:** none

## Scope

Bootstrap the Python package managed with `uv`, declare all project dependencies upfront (so downstream parallel workers never contend on `pyproject.toml`), implement the kernel-agnostic `Kernel` protocol and core geometry value types from `ARCHITECTURE.md` §3, provide a lazy-loading kernel registry, and create a reusable kernel conformance test suite that every concrete backend (`OcctKernel`, `ManifoldKernel`, future backends) will run against.

## Files to Create / Modify

- `pyproject.toml` (create)
- `.gitignore` (modify: append `.cad-cache/` so build artifacts stay untracked)
- `cad/__init__.py` (create)
- `cad/cli.py` (create: minimal stub `main()` entrypoint so `uv run cad --help` works immediately; fleshed out in `T014`)
- `cad/kernel/__init__.py` (create: lazy backend registry `get_kernel`, `list_kernels`, `register_kernel`, `BUILTIN_KERNELS`)
- `cad/kernel/protocol.py` (create: all opaque IDs, dataclasses, `KernelError`, `Kernel` Protocol, `compute_entity_signature`, and 4x4 row-major rigid-transform helpers)
- `tests/__init__.py` (create)
- `tests/conftest.py` (create)
- `tests/kernel_conformance.py` (create: reusable conformance test suite helper `run_kernel_conformance_suite(kernel_factory)` covering primitives, 2D wires/faces, extrude, revolve, booleans, transforms, mirror, validation, mass properties, bounding box, min_distance, interference, tessellation + pick-map invariants, and normalized errors)
- `tests/test_kernel_protocol.py` (create: unit tests for types, signatures, matrix math, error formatting, and lazy kernel registry)

## Concrete Interfaces & APIs

### `pyproject.toml`
- `name = "cad-agent"`, `version = "0.1.0"`, `requires-python = ">=3.12"`
- `[project.scripts]`: `cad = "cad.cli:main"`
- Core dependencies (all verified installable on Linux x86_64):
  - `cadquery-ocp>=7.8`
  - `manifold3d>=3.0`
  - `numpy>=1.26`
  - `pydantic>=2.7`
  - `trimesh>=4.4`
  - `pillow>=10.0`
  - `matplotlib>=3.8`
  - `pyvista>=0.44`
  - `fastapi>=0.115`
  - `uvicorn[standard]>=0.30`
  - `watchfiles>=0.24`
  - `mcp>=1.2`
  - `httpx>=0.27`
  - `pyyaml>=6.0`
- Dev dependency group (`[dependency-groups]`): `pytest>=8.0`, `ruff>=0.6`, `pytest-asyncio>=0.24`
- Build backend: `hatchling` with `[tool.hatch.build.targets.wheel] packages = ["cad", "evals"]` (only include `cad` initially or list `packages = ["cad"]` and configure `pytest` `pythonpath = ["."]` so `evals` is always importable without requiring `evals/` to exist in T001).

### `cad/kernel/protocol.py`
Exact types from `ARCHITECTURE.md` §3 (millimeters, Z-up, radians):
- `ShapeId = NewType("ShapeId", int)`
- `FaceId = NewType("FaceId", int)`
- `EdgeId = NewType("EdgeId", int)`
- `WireId = NewType("WireId", int)`
- `Vec3 = tuple[float, float, float]`
- `Mat4 = tuple[float, ...]` (16-element row-major rigid transform, mm)
- `Plane(origin: Vec3, normal: Vec3, x_dir: Vec3)` with classmethod helpers `Plane.xy(z=0.0)`, `Plane.xz(y=0.0)`, `Plane.yz(x=0.0)`, `Plane.from_normal(origin, normal, x_dir=None)`
- 2D curve segments:
  - `Line2D(start: tuple[float, float], end: tuple[float, float])`
  - `Arc2D(start: tuple[float, float], mid: tuple[float, float], end: tuple[float, float])`
  - `Circle2D(center: tuple[float, float], radius: float)`
  - `Spline2D(points: Sequence[tuple[float, float]], closed: bool = False)`
  - `Curve2D = Line2D | Arc2D | Circle2D | Spline2D`
- Descriptors & results (all `@dataclass(frozen=True)`):
  - `BBox(min_pt: Vec3, max_pt: Vec3)` with properties `size: Vec3`, `center: Vec3`
  - `EntityDescriptor(id: int, kind: Literal["solid", "face", "edge", "vertex"], geom_type: Literal["plane", "cylinder", "cone", "sphere", "torus", "nurbs", "line", "circle", "ellipse", "bspline", "point", "solid"], bbox: BBox, centroid: Vec3, area_or_length: float, normal_or_axis: Vec3 | None = None, radius: float | None = None, signature: str = "")`
  - `MassProperties(volume: float, surface_area: float, center_of_mass: Vec3, inertia_tensor: tuple[tuple[float, float, float], ...])`
  - `ValidationResult(valid: bool, is_closed_manifold: bool, solid_count: int, issues: tuple[str, ...])`
  - `DistanceResult(distance: float, point_a: Vec3, point_b: Vec3)`
  - `Interference(part_a: str, part_b: str, overlap_volume: float, min_distance: float)` (alias `InterferenceResult = Interference`)
  - `Tessellation(positions: np.ndarray, normals: np.ndarray, indices: np.ndarray, edge_positions: np.ndarray, face_tri_ranges: np.ndarray, edge_seg_ranges: np.ndarray, faces: tuple[EntityDescriptor, ...], edges: tuple[EntityDescriptor, ...])` (alias `TessellationMesh = Tessellation`)
  - `KernelCapabilities(name: str, version: str, variable_fillet: bool, draft: bool, loft_with_guides: bool, op_history: bool, step_assembly_io: bool, usd_brep_native: bool)`
- `KernelErrorCode = Literal["INVALID_INPUT", "NON_MANIFOLD", "BOOLEAN_FAILED", "FILLET_FAILED", "SHELL_FAILED", "UNSUPPORTED_OP", "IO_ERROR"]`
- `class KernelError(Exception)` with attributes `.code`, `.op`, `.message`, `.entity_ids: tuple[int, ...]`
- `class Kernel(Protocol)` with all methods from `ARCHITECTURE.md` §3:
  - `capabilities`, `close`
  - `make_wire`, `make_face`
  - `make_box`, `make_cylinder`, `make_cone`, `make_sphere`, `extrude`, `revolve`, `sweep`, `loft`
  - `boolean`, `fillet`, `chamfer`, `shell`, `draft`, `transform`, `mirror`
  - `entities`, `validate`, `bounding_box`, `mass_properties`, `min_distance`, `interference`
  - `tessellate`, `import_step`, `export_step`
  - `last_face_history`
- Helper functions:
  - `compute_entity_signature(kind, geom_type, centroid, area_or_length, normal_or_axis=None, radius=None, precision=3) -> str` (stable deterministic sha256 prefix over quantized geometric properties; canonicalizes `-0.0` to `0.0`)
  - `mat4_identity() -> Mat4`
  - `mat4_translate(dx: float, dy: float, dz: float) -> Mat4`
  - `mat4_rotate_axis(axis: Vec3, angle_rad: float, origin: Vec3 = (0.0, 0.0, 0.0)) -> Mat4`
  - `mat4_multiply(a: Mat4, b: Mat4) -> Mat4`
  - `mat4_apply_point(m: Mat4, pt: Vec3) -> Vec3`

### `cad/kernel/__init__.py`
- `BUILTIN_KERNELS: dict[str, tuple[str, str]] = {"occt": ("cad.kernel.occt", "OcctKernel"), "manifold": ("cad.kernel.manifold", "ManifoldKernel"), "smlib": ("cad.kernel.adapters", "SmlibKernel"), "rust_brep": ("cad.kernel.adapters", "RustBrepKernel")}`
- `register_kernel(name: str, factory: Callable[[], Kernel]) -> None`
- `list_kernels() -> list[str]`
- `get_kernel(name: str = "occt") -> Kernel` (lazily imports module/class via `importlib.import_module`; raises `KeyError` for unknown kernel names)

### `tests/kernel_conformance.py`
- Reusable pytest helper functions or `KernelConformanceTests` base class validating:
  1. `capabilities()` returns valid `KernelCapabilities`
  2. `make_box`, `make_cylinder`, `make_cone`, `make_sphere` produce valid closed manifolds with accurate volume & bounding boxes within 1%
  3. `make_wire` + `make_face` (outer + circular hole) + `extrude` (normal & symmetric) produces valid manifold with expected net volume
  4. `revolve` of rectangular profile produces valid hollow ring/annulus with expected volume (`pi * (R^2 - r^2) * h`)
  5. `boolean` (`union`, `cut`, `intersect`) produces accurate volumes and raises `KernelError` on invalid input
  6. `transform` (translate + rotate) and `mirror` preserve volume and move centroid accurately
  7. `entities(shape, "face")` and `entities(shape, "edge")` return non-empty `EntityDescriptor` lists with non-empty unique/quantized `signature`s and valid normals/bboxes
  8. `min_distance` and `interference` distinguish separated parts (`overlap_volume == 0, min_distance > 0`) from overlapping parts (`overlap_volume > 0, min_distance == 0`)
  9. `tessellate` returns valid `float32`/`uint32` arrays with consistent `face_tri_ranges` summing to `len(indices)` and `edge_seg_ranges` matching `edge_positions`
  10. `close()` cleans up cleanly without raising

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv sync
uv run pytest tests/test_kernel_protocol.py -v
uv run python -c "from cad.kernel.protocol import Kernel, EntityDescriptor, Tessellation, KernelError, compute_entity_signature; from cad.kernel import list_kernels; assert set(['occt','manifold','smlib','rust_brep']).issubset(list_kernels())"
uv run cad --help
uv run ruff check cad/ tests/
```

## Out of Scope

- Do NOT implement `OcctKernel`, `ManifoldKernel`, or external adapters (`T002`, `T003`).
- Do NOT implement `cad/dsl/`, `cad/runtime/`, `cad/agent/`, `cad/server/`, `viewer/`, or `evals/`.
- Do NOT modify `ARCHITECTURE.md` or `reference/`.
