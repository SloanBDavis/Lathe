# T018: Standard Mechanical Features (ISO Holes, Counterbore/Countersink, Grid Patterns, Ribs) & 2D Sketch Helpers

**Dependencies:** F015 (Audit Wave 2 — parallel with T015)

## Scope

Add the high-frequency mechanical engineering primitives and 2D sketch helpers that agents otherwise re-implement manually in every model (e.g., manual hex-socket trig and manual counterbore stacks in `/workspace/lathe-hand/model.py:303, 310`), strictly above the kernel protocol with zero concrete kernel dependencies:
1. **2D Sketch Helpers (`cad/dsl/sketch.py`)**:
   - `Sketch.regular_polygon(sides, radius, circumscribed=False, center=(0,0), angle_deg=0.0)`
   - `Sketch.rounded_rect(width, height, corner_radius, center=(0,0))`
   - `Sketch.polygon_hole(points)` and `Sketch.slot_hole(length, width, center=(0,0), angle_deg=0.0)`
   - `Sketch.mirror(axis="x" | "y", offset=0.0)`
   - `Sketch.offset(distance: float)` (2D closed polyline/polygon inward/outward offset with miter/bevel handling and non-collapse validation)
2. **Standard Mechanical Hole, Pattern & Rib Features (`cad/dsl/features.py` + `cad/dsl/part.py`)**:
   - Curated ISO metric fastener table (`M2`, `M2.5`, `M3`, `M4`, `M5`, `M6`, `M8`, `M10`, `M12`) with ISO 273 close/normal/loose clearance diameters, ISO 68-1 tap-drill diameters, DIN 912 socket-head counterbore diameter/depth, and ISO 10642 90° countersink diameter.
   - `Part.hole(...)`, `Part.counterbore_hole(...)`, `Part.countersink_hole(...)`, `Part.metric_clearance_hole(...)`, `Part.metric_tapped_hole(...)`.
   - `Part.pattern_grid(nx, ny, dx, dy, plane=None)` and `Part.rib(sketch, thickness, symmetric=True)`.

## Files to Create / Modify

- `cad/dsl/features.py` (create)
- `cad/dsl/sketch.py` (modify)
- `cad/dsl/part.py` (modify)
- `tests/test_features_and_sketch.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/dsl/sketch.py`
- `Sketch.regular_polygon(self, sides: int, radius: float, *, circumscribed: bool = False, center: Point = (0.0, 0.0), angle_deg: float = 0.0) -> Self`:
  - Requires `sides >= 3` and `radius > 0`.
  - When `circumscribed=False` (default), `radius` is circumradius (center-to-vertex); when `circumscribed=True`, `radius` is inradius / half-across-flats (`circum_r = radius / cos(pi / sides)` — ideal for hex flats!).
  - Builds a closed CCW polygon rotated by `angle_deg`.
- `Sketch.rounded_rect(self, width: float, height: float, corner_radius: float, center: Point = (0.0, 0.0)) -> Self`:
  - Requires `width > 0`, `height > 0`, `0 <= corner_radius <= min(width, height) / 2`.
  - If `corner_radius == 0`: delegates to `self.rect(...)`.
  - Otherwise builds 4 straight sides + 4 quarter-circle `Arc2D` corners cleanly (handling the degenerate `corner_radius == min(w, h) / 2` slot/circle case without zero-length line segments!).
- `Sketch.polygon_hole(self, points: Sequence[Point]) -> Self`
- `Sketch.slot_hole(self, length: float, width: float, center: Point = (0.0, 0.0), angle_deg: float = 0.0) -> Self`
- `Sketch.mirror(self, axis: Literal["x", "y"] = "x", offset: float = 0.0) -> Sketch`:
  - Returns a new `Sketch` on the same `plane` with all outer curves and hole curves reflected across `x = offset` (`axis == "x"`, i.e., flips X) or `y = offset` (`axis == "y"`, i.e., flips Y). Supports `Line2D`, `Arc2D`, `Circle2D`, `Spline2D`.
- `Sketch.offset(self, distance: float) -> Sketch`:
  - Returns a new `Sketch` on the same `plane` offsetting a closed single-circle (`Circle2D(c, r + distance)`) or closed `Line2D` polygon loop outward (`distance > 0`) or inward (`distance < 0`) via exact edge-normal parallel-line intersection (miter offset with self-intersection / area-collapse validation, raising `ValueError` if offset collapses the loop or if unsupported non-line mixed curves cannot be analytically offset).

### 2. `cad/dsl/features.py`
- Frozen `MetricFastenerSpec` dataclass + `ISO_METRIC_FASTENERS: dict[str, MetricFastenerSpec]`:
  ```python
  @dataclass(frozen=True)
  class MetricFastenerSpec:
      name: str               # e.g. "M3"
      nominal_d: float        # 3.0 mm
      pitch: float            # 0.5 mm (coarse)
      tap_drill_d: float      # 2.5 mm
      clearance_close: float  # 3.2 mm (ISO 273 fine)
      clearance_normal: float # 3.4 mm (ISO 273 medium)
      clearance_loose: float  # 3.6 mm (ISO 273 coarse)
      cbore_d: float          # 6.0 mm (DIN 912 SHCS head + radial clearance)
      cbore_depth: float      # 3.2 mm (DIN 912 head height + 0.2 mm)
      csink_d: float          # 6.4 mm (ISO 10642 90° flat head)
  ```
  Populate exact ISO 273 / DIN 912 / ISO 10642 values for `M2`, `M2.5`, `M3`, `M4`, `M5`, `M6`, `M8`, `M10`, `M12`.
- Pure helper functions (using only `Part`, `Plane`, `Sketch`, no kernel imports) invoked by `Part`:
  - `_resolve_hole_depth(part: Part, depth: float | None) -> float`: when `depth is None` (through-all), computes a safe span exceeding `part.bbox()` diagonal (`hypot(*size) + 2.0`) and starts cutter `1.0 mm` above the entry plane (`+plane.normal`) so no coplanar tangent artifacts occur!
  - `make_hole_cutter(...)`, `make_counterbore_cutter(...)`, `make_countersink_cutter(...)` (using `Part.cone` for the 90°/custom countersink bevel + `Part.cylinder` for the shank, starting cleanly above the surface to avoid coplanar boolean seams).

### 3. `cad/dsl/part.py`
- Hole methods (cut along `-plane.normal` starting at `plane.origin` + local 2D `center`):
  - `Part.hole(self, diameter: float, depth: float | None = None, *, plane: Plane | None = None, center: tuple[float, float] = (0.0, 0.0)) -> Part`
    - Default `plane`: top planar face (`Plane((0, 0, self.bbox().max_pt[2]), Z, X)`).
  - `Part.counterbore_hole(self, diameter: float, cbore_diameter: float, cbore_depth: float, depth: float | None = None, *, plane: Plane | None = None, center: tuple[float, float] = (0.0, 0.0)) -> Part`
    - Validates `cbore_diameter > diameter > 0`, `cbore_depth > 0`, and `depth is None or depth > cbore_depth`.
  - `Part.countersink_hole(self, diameter: float, csink_diameter: float, csink_angle_deg: float = 90.0, depth: float | None = None, *, plane: Plane | None = None, center: tuple[float, float] = (0.0, 0.0)) -> Part`
    - Validates `csink_diameter > diameter > 0`, `0 < csink_angle_deg < 180`.
  - `Part.metric_clearance_hole(self, spec: str, *, fit: Literal["close", "normal", "loose"] = "normal", head: Literal["none", "cbore", "csink"] = "none", depth: float | None = None, plane: Plane | None = None, center: tuple[float, float] = (0.0, 0.0)) -> Part`
  - `Part.metric_tapped_hole(self, spec: str, depth: float | None = None, *, plane: Plane | None = None, center: tuple[float, float] = (0.0, 0.0)) -> Part`
- Pattern & Rib methods:
  - `Part.pattern_grid(self, nx: int, ny: int, dx: float, dy: float, *, plane: Plane | None = None) -> list[Part]`:
    - Validates `nx >= 1`, `ny >= 1`; generates `nx * ny` translated copies along `plane.x_dir` and `plane.normal × plane.x_dir` (defaults to world X/Y).
  - `Part.rib(self, sketch: Sketch, thickness: float, symmetric: bool = True) -> Part`:
    - Extrudes `sketch` by `thickness` (`symmetric=symmetric`) and unions it with `self`.

### 4. Tests (`tests/test_features_and_sketch.py`)
Verify on BOTH `OcctKernel` and `ManifoldKernel` (where supported, and strictly on `OcctKernel`):
- `Sketch.regular_polygon(6, radius=5, circumscribed=True)` has exact across-flats distance `10.0 mm` and exact hexagon area `2 * sqrt(3) * 5^2`.
- `Sketch.rounded_rect(20, 10, 2)` extruded by `5` has exact volume `5 * (200 - (16 - 4*pi))`, `valid=True`, and `4` cylindrical corner faces of radius `2.0`.
- `Sketch.mirror("x")` and `Sketch.offset(+2.0)` / `Sketch.offset(-2.0)` produce exact expected areas, and collapsed inward offset raises `ValueError`.
- `Part.hole` (blind & through), `Part.counterbore_hole`, `Part.countersink_hole`, `Part.metric_clearance_hole("M3", head="cbore")`, and `Part.metric_tapped_hole("M4", depth=8)` produce valid single-solid parts with exact analytical volume removal (verified to `< 1e-3` on OCCT).
- `Part.pattern_grid(3, 2, 10, 15)` produces 6 parts at exact grid centroids.
- `Part.rib()` produces a valid single-solid unioned rib on an L-bracket.
- Verify NO concrete kernel (`OCP`, `manifold3d`) is imported anywhere in `cad/dsl/features.py` or `cad/dsl/sketch.py`.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_features_and_sketch.py tests/test_dsl.py -v
uv run python -c "
import pathlib
for p in pathlib.Path('cad/dsl').glob('*.py'):
    src = p.read_text()
    assert 'import OCP' not in src and 'from OCP' not in src and 'manifold3d' not in src, f'Kernel leak in {p}'
"
uv run ruff check cad/dsl/features.py cad/dsl/sketch.py cad/dsl/part.py tests/test_features_and_sketch.py
```

## Out of Scope

- Do NOT modify `cad/dsl/__init__.py`, `cad/dsl/params.py`, `cad/dsl/context.py`, `cad/dsl/assembly.py`, `cad/runtime/*`, `cad/cli.py`, or `cad/kernel/*`.
- Do NOT model physical helical 3D screw threads (explicitly deferred per `AUDIT_REPORT.md`).
