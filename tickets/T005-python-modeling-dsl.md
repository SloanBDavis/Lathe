# T005: Python Modeling DSL (`cad/dsl/`)

**Dependencies:** T001, T002

## Scope

Implement the kernel-agnostic Python Modeling DSL under `cad/dsl/` (~1.5k LOC target). User `model.py` scripts import ONLY from `cad.dsl` (never a concrete kernel like `OCP` or `manifold3d`). The DSL provides declarative `Param` definitions with bounds/units/JSON-Schema/sweep generation, fluent `Sketch`, `Part`, and `Assembly` modeling APIs, geometric entity selectors (built once above `Kernel.entities()`), automatic source-line provenance tagging (`inspect.currentframe()` + `with feature("...")` + `last_face_history()` / signature-diff fallback), and `expect_*()` verification assertions.

## Files to Create / Modify

- `cad/dsl/__init__.py` (create: clean public re-exports for `model.py` authors)
- `cad/dsl/params.py` (create: `Param`, `Params`, JSON Schema & sweep sample generators)
- `cad/dsl/context.py` (create: `BuildContext`, `build_context(kernel)`, `current_context()`, `feature(name)`, `ProvenanceTracker`, `ExpectationRecord`, `expect_volume`, `expect_bbox`, `expect_clearance`, `expect_no_interference`, `expect_custom`)
- `cad/dsl/selectors.py` (create: `Axis`, `X`, `Y`, `Z`, `NEG_X`, `NEG_Y`, `NEG_Z`, `EntitySet`, `FaceSelector`, `EdgeSelector`, `SolidSelector`)
- `cad/dsl/sketch.py` (create: fluent `Sketch` builder for 2D profiles & holes)
- `cad/dsl/part.py` (create: fluent `Part` builder wrapping `ShapeId` with transforms, patterns, booleans, local modifiers, queries)
- `cad/dsl/assembly.py` (create: `Assembly`, `AssemblyNode`, `ModelOutput`)
- `tests/test_dsl.py` (create)

## Concrete Interfaces & APIs

### `cad/dsl/params.py`
- `Param(default: float | int | bool | str, min: float | None = None, max: float | None = None, step: float | None = None, unit: str = "mm", description: str = "")`
- `class Params`:
  - Declarative dataclass/descriptor-style parameter container subclassed in `model.py`:
    ```python
    class MyParams(Params):
        width = Param(default=60.0, min=30.0, max=120.0, step=1.0, unit="mm", description="Plate width")
        teeth = Param(default=20, min=12, max=60, step=1, unit="count")
    ```
  - `Params.from_overrides(overrides: Mapping[str, Any] | None = None) -> Self`: validates types and min/max bounds (raises `ValueError` if out of bounds).
  - `to_dict() -> dict[str, Any]`
  - `@classmethod def to_json_schema(cls) -> dict[str, Any]`: returns JSON Schema draft-07 object with `properties` containing `type`, `default`, `minimum`, `maximum`, `multipleOf` (`step`), `x-unit`, `description` for direct consumption by `viewer/` `ParamPanel`.
  - `@classmethod def sweep_samples(cls) -> list[tuple[str, dict[str, Any]]]`: generates deterministic boundary parameter sets (all-min, all-max, plus per-numeric-param min/max perturbations around defaults, capped reasonably e.g. ≤10 samples) for Stage 2c parametric sweep verification.

### `cad/dsl/context.py`
- `class BuildContext`:
  - Holds `kernel: Kernel`, `provenance: ProvenanceTracker`, `expectations: list[ExpectationRecord]`, `feature_stack: list[str]`, `model_file: str | None`.
  - `record_op(op_name: str, shape_id: ShapeId, prev_shape_ids: Sequence[ShapeId] = (), caller_depth: int = 2) -> None`:
    - Inspects call stack to locate the outermost frame outside `cad/dsl/` (the `model.py` line).
    - Builds provenance label `f"{filename}:{lineno}"` or `f"{filename}:{lineno} ({feature_name})"` when inside `with feature("flange"):`.
    - Queries `kernel.last_face_history()` when `kernel.capabilities().op_history` is `True` to propagate provenance for preserved faces and tag newly generated faces; falls back to `EntityDescriptor.signature` set diffing before vs. after the op when `op_history` is `False`.
  - `face_provenance(shape_id: ShapeId) -> dict[int, str]` (maps `FaceId` -> provenance label).
- `build_context(kernel: Kernel, model_file: str | None = None) -> ContextManager[BuildContext]`
- `feature(name: str) -> ContextManager[None]`
- Verification expectation helpers (recorded in active `BuildContext` and evaluated during Stage 2):
  - `expect_volume(part: Part, target: float, tol_pct: float = 1.0, name: str = "")`
  - `expect_bbox(part: Part, size: Vec3, tol: float = 0.5, name: str = "")`
  - `expect_clearance(part_a: str | Part, part_b: str | Part, min_clearance: float, name: str = "")`
  - `expect_no_interference(assembly: Assembly, tol: float = 1e-3, name: str = "")`
  - `expect_custom(name: str, passed: bool, message: str = "", actual: Any = None, expected: Any = None)`

### `cad/dsl/selectors.py`
- Axis constants: `X = (1.0, 0.0, 0.0)`, `Y = (0.0, 1.0, 0.0)`, `Z = (0.0, 0.0, 1.0)`, `NEG_X`, `NEG_Y`, `NEG_Z`.
- `class EntitySet(Sequence[EntityDescriptor])`:
  - Chainable pure-Python geometric filters over `list[EntityDescriptor]`:
    - Directional extremes: `.top()`, `.bottom()`, `.left()`, `.right()`, `.front()`, `.back()`, `.extreme(axis: Vec3, tol: float = 1e-3)`
    - Size: `.largest()`, `.smallest()`, `.area_gt(v)`, `.area_lt(v)`, `.length_gt(v)`, `.length_lt(v)`
    - Orientation: `.parallel_to(axis: Vec3, tol: float = 1e-2)`, `.perpendicular_to(axis: Vec3, tol: float = 1e-2)`, `.normal_to(axis: Vec3, tol: float = 1e-2)`
    - Geometry type & radius: `.of_type(*geom_types: str)`, `.planar()`, `.cylindrical()`, `.circular()`, `.linear()`, `.radius(r: float, tol: float = 1e-2)`
    - Spatial proximity: `.near(point: Vec3, max_dist: float | None = None)` (sorts by distance to `point`, optionally filtering by `max_dist`), `.in_bbox(bbox: BBox)`
    - Generic: `.filter(predicate: Callable[[EntityDescriptor], bool])`, `.sort_by(key)`, `.first()`, `.last()`, `.single()` (raises `ValueError` if count != 1), `.ids() -> list[int]`

### `cad/dsl/sketch.py`
- `class Sketch`:
  - `Sketch(plane: Plane | None = None)` (defaults to `Plane.xy()`).
  - Closed primitives: `.rect(width, height, center=(0, 0))`, `.circle(radius, center=(0, 0))`, `.polygon(points: Sequence[tuple[float, float]])`, `.slot(length, width, center=(0, 0), angle_deg=0.0)`.
  - Path builder: `.move_to(x, y)`, `.line_to(x, y)`, `.arc_to(mid_xy, end_xy)`, `.spline(points, closed=False)`, `.close()`.
  - Holes: `.hole(sketch_or_curves)` / `.circle_hole(radius, center=(0, 0))` / `.rect_hole(width, height, center=(0, 0))`.
  - Materialization: `.to_wire() -> WireId`, `.to_face() -> FaceId`.
  - Shorthand directly to `Part`: `.extrude(distance, symmetric=False) -> Part`, `.revolve(axis_origin, axis_dir, angle_deg=360.0) -> Part`.

### `cad/dsl/part.py`
- `class Part`:
  - Wraps `shape_id: ShapeId` + optional `name: str` + optional `color: tuple[float, float, float] | None`.
  - Constructors (classmethods):
    - `Part.box(dx, dy, dz, plane=Plane.xy(), centered=(False, False, False))`
    - `Part.cylinder(radius, height, plane=Plane.xy(), centered_z=False)`
    - `Part.cone(r1, r2, height, plane=Plane.xy())`
    - `Part.sphere(radius, center=(0, 0, 0))`
    - `Part.extrude(sketch_or_face, distance, symmetric=False)`
    - `Part.revolve(sketch_or_face, axis_origin, axis_dir, angle_deg=360.0)`
    - `Part.sweep(profile_sketch, path_sketch)`
    - `Part.loft(sketches: Sequence[Sketch], ruled=False)`
    - `Part.import_step(path: str) -> dict[str, Part]`
  - Operations (return new immutable `Part` and record provenance):
    - `.union(*others: Part)` (also `|`), `.cut(*others: Part)` (also `-`), `.intersect(*others: Part)` (also `&`)
    - `.fillet(edges: EntitySet | Sequence[int | EntityDescriptor], radius: float)`
    - `.chamfer(edges: EntitySet | Sequence[int | EntityDescriptor], d1: float, d2: float | None = None)`
    - `.shell(open_faces: EntitySet | Sequence[int | EntityDescriptor], thickness: float)`
    - `.draft(faces: EntitySet | Sequence[int | EntityDescriptor], pull_dir: Vec3, angle_deg: float, neutral_plane: Plane)`
    - `.translate(dx, dy, dz)`, `.rotate(axis: Vec3, angle_deg: float, origin: Vec3 = (0, 0, 0))`, `.transform(matrix: Mat4)`, `.mirror(plane: Plane)`
    - `.pattern_linear(count: int, spacing: Vec3) -> list[Part]`
    - `.pattern_circular(count: int, axis_origin: Vec3 = (0, 0, 0), axis_dir: Vec3 = Z, total_angle_deg: float = 360.0) -> list[Part]`
  - Queries:
    - `.faces() -> EntitySet`, `.edges() -> EntitySet`, `.solids() -> EntitySet`
    - `.bbox() -> BBox`, `.mass_properties() -> MassProperties`, `.validate() -> ValidationResult`
    - `.min_distance(other: Part) -> DistanceResult`
    - `.named(name: str, color: tuple[float, float, float] | None = None) -> Part`

### `cad/dsl/assembly.py`
- `class Assembly`:
  - `Assembly(name: str = "assembly")`
  - `.add(name: str, part: Part, transform: Mat4 | None = None, color: tuple[float, float, float] | None = None) -> Assembly`
  - `.add_instance(name: str, source_part: Part, translate: Vec3 = (0,0,0), rotate: tuple[Vec3, float] | None = None, color=None) -> Assembly`
  - `.bodies() -> dict[str, tuple[Part, tuple[float, float, float] | None]]`
  - `.check_interferences(clearance_tol: float = 0.0) -> list[Interference]`
  - `.check_clearance(name_a: str, name_b: str) -> DistanceResult`
  - `.export_step(path: str) -> None`
- Script entrypoint convention for `model.py`:
  - A `model.py` script defines an optional `PARAMS` subclass of `Params` (or module-level `PARAMS = MyParams`) and a `build(params) -> Part | Assembly` function (or assigns top-level `RESULT: Part | Assembly`).

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_dsl.py -v
uv run python -c "
import ast, pathlib
for p in pathlib.Path('cad/dsl').glob('*.py'):
    src = p.read_text()
    assert 'import OCP' not in src and 'from OCP' not in src and 'manifold3d' not in src, f'Concrete kernel leaked into {p}'
"
uv run ruff check cad/dsl/ tests/test_dsl.py
```

`tests/test_dsl.py` MUST verify on `OcctKernel`:
1. `Params` validation, out-of-bounds rejection, `to_json_schema()`, and `sweep_samples()`.
2. `Sketch` + `Part` fluent chains: bracket with hole cut, fillet on `.edges().parallel_to(Z)`, chamfer, shell, loft, sweep, circular bolt-hole pattern, and `Assembly` interference & clearance checks.
3. Provenance tracking: faces created inside `with feature("flange"):` report `"flange"` and the exact `model.py` / test source line number in `ctx.face_provenance(...)`.
4. `expect_volume`, `expect_bbox`, `expect_no_interference` record pass/fail expectations in `BuildContext`.

## Out of Scope

- Do NOT modify `cad/kernel/*` or `cad/runtime/*`.
- Do NOT implement subprocess sandboxing (`T007`), agent loop (`T009`), viewer (`T006`), or eval cases (`T011`/`T012`).
