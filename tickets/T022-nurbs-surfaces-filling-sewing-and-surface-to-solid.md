# T022: Freeform NURBS/Bezier Surfaces, Coons/Filling Patches & Surface-to-Solid Sewing

**Dependencies:** T021 (OCCT Coverage Wave 6 — parallel with T023)

## Scope

Enable true industrial surfacing and hybrid surface-to-solid modeling (ergonomic enclosures, impeller blades, aerodynamic cowlings, N-sided blend patches) via OCCT's NURBS/plate surface engine, while keeping solids and surfaces cleanly typed in `cad/dsl/surfaces.py`:

1. **BSpline / NURBS & Bezier Surfaces**:
   - Control-net NURBS surface (`Geom_BSplineSurface` with optional rational `weights` and U/V periodicity).
   - 2D grid point interpolation surface (`GeomAPI_PointsToBSplineSurface`).
   - Rational/non-rational Bezier patch (`Geom_BezierSurface`).
2. **Boundary-Driven Freeform Surfaces**:
   - 2-, 3-, or 4-sided Coons / Stretch / Curved patch (`GeomFill_BSplineCurves` with `GeomFill_StretchStyle`, `GeomFill_CoonsStyle`, `GeomFill_CurvedStyle`).
   - N-sided constrained Plate / Filling patch (`BRepOffsetAPI_MakeFilling`) supporting arbitrary boundary edges/wires, `G0`/`G1`/`G2` continuity against adjacent support faces, and interior point constraints!
3. **Constructed Open Sheets (Planar, Ruled, Extruded, Revolved Surfaces)**:
   - Open sheet faces/shells from 2D/3D wires via `BRepBuilderAPI_MakeFace`, `BRepFill.Face_s`/`Shell_s`, `BRepPrimAPI_MakePrism`, and `BRepPrimAPI_MakeRevol`.
4. **Surface Sewing & Solidification (`sew_shapes`)**:
   - Sew multiple open faces/shells within tolerance via `BRepBuilderAPI_Sewing`, close into a `TopoDS_Solid` via `BRepBuilderAPI_MakeSolid`, and fix shell/solid orientation via `ShapeFix_Solid` so the resulting `Part` passes `validate()` as a closed manifold solid!
   - Integrates directly with `thicken()` from `T021` (`Surface.thicken(thickness) -> Part`).

## Files to Create / Modify

- `cad/kernel/_occt_surfaces.py` (create — owns all OCCT surface builders & sewing logic)
- `cad/kernel/protocol.py` (modify — add surface construction & `sew_shapes` protocol methods + `freeform_surfaces: bool = False` on `KernelCapabilities`)
- `cad/kernel/occt.py` (modify — thin delegation to `_occt_surfaces.py`, set `freeform_surfaces=True`)
- `cad/kernel/manifold.py` (modify — raise `KernelError("UNSUPPORTED_OP", ...)` for freeform surface & sewing ops)
- `cad/kernel/adapters.py` (modify — forward new methods)
- `cad/dsl/surfaces.py` (create — `Surface` immutable handle class with `.thicken()`, `.sew()`, `.area()`, `.bbox()`, `.transform()`, `.mirror()`)
- `cad/dsl/__init__.py` (modify — export `Surface`)
- `tests/test_surfaces_and_sewing.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/kernel/protocol.py`
```python
FillingContinuity = Literal["g0", "g1", "g2"]
CoonsStyle = Literal["stretch", "coons", "curved"]

class Kernel(Protocol):
    def make_bspline_surface(
        self,
        poles: Sequence[Sequence[Vec3]],
        *,
        u_degree: int = 3,
        v_degree: int = 3,
        weights: Sequence[Sequence[float]] | None = None,
        u_periodic: bool = False,
        v_periodic: bool = False,
    ) -> ShapeId: ...

    def interpolate_surface(
        self,
        points: Sequence[Sequence[Vec3]],
        *,
        min_degree: int = 3,
        max_degree: int = 8,
        tolerance: float = 1e-4,
    ) -> ShapeId: ...

    def make_bezier_surface(
        self,
        poles: Sequence[Sequence[Vec3]],
        *,
        weights: Sequence[Sequence[float]] | None = None,
    ) -> ShapeId: ...

    def make_coons_surface(
        self,
        boundary_wires: Sequence[WireId],
        *,
        style: CoonsStyle = "coons",
    ) -> ShapeId: ...

    def make_filling_surface(
        self,
        boundary_wires: Sequence[WireId],
        *,
        continuity: FillingContinuity = "g0",
        support_faces: Sequence[tuple[int, FaceId]] = (),
        constraint_points: Sequence[Vec3] = (),
        degree: int = 3,
    ) -> ShapeId: ...

    def make_ruled_surface(self, wire_a: WireId, wire_b: WireId) -> ShapeId: ...

    def make_extruded_surface(
        self, wire: WireId, direction: Vec3, distance: float
    ) -> ShapeId: ...

    def make_revolved_surface(
        self, wire: WireId, axis_origin: Vec3, axis_dir: Vec3, angle_rad: float
    ) -> ShapeId: ...

    def make_planar_surface(
        self, outer: WireId, holes: Sequence[WireId] = ()
    ) -> ShapeId: ...

    def sew_shapes(
        self,
        shapes: Sequence[ShapeId],
        *,
        tolerance: float = 1e-4,
        make_solid: bool = True,
    ) -> ShapeId: ...
```
- Extend `KernelCapabilities`: `freeform_surfaces: bool = False`.

### 2. `cad/kernel/_occt_surfaces.py` (Verified OCP 8.0.1.2 Implementation)
- **`make_bspline_surface`**:
  - Validate rectangular grid `(nu, nv)` with `nu >= 2`, `nv >= 2`, finite coordinates, and `1 <= u_degree < nu`, `1 <= v_degree < nv`.
  - Populate `Array2_gp_Pnt(1, nu, 1, nv)` (and optional `Array2_double` weights > 0).
  - Build uniform clamped knot vectors (`Array1_double`, `Array1_int` multiplicities) and construct `Geom_BSplineSurface(...)` -> `BRepBuilderAPI_MakeFace(surf, 1e-6).Face()`.
- **`interpolate_surface`**:
  - Populate `Array2_gp_Pnt(1, nu, 1, nv)` -> `GeomAPI_PointsToBSplineSurface(arr, min_degree, max_degree, GeomAbs_C2, tolerance)` -> `BRepBuilderAPI_MakeFace(fit.Surface(), 1e-6).Face()`.
- **`make_bezier_surface`**:
  - Populate `Array2_gp_Pnt` (+ optional `Array2_double` weights) -> `Geom_BezierSurface` -> `BRepBuilderAPI_MakeFace`.
- **`make_coons_surface`**:
  - Require `2 <= len(boundary_wires) <= 4`; convert each wire's single curve to `Geom_BSplineCurve` (`GeomConvert.CurveToBSplineCurve_s`), orient end-to-end, map `style` to `GeomFill_StretchStyle` / `GeomFill_CoonsStyle` / `GeomFill_CurvedStyle`, call `GeomFill_BSplineCurves(...)` -> `BRepBuilderAPI_MakeFace(filler.Surface(), 1e-6)`.
- **`make_filling_surface`**:
  - `fill = BRepOffsetAPI_MakeFilling(degree)`.
  - Map `continuity` to `GeomAbs_C0` / `GeomAbs_G1` / `GeomAbs_G2`.
  - Add each boundary edge from `boundary_wires`; if `(edge_idx, face_id)` appears in `support_faces`, call `fill.Add(edge, support_face, cont_enum)` so the patch meets the support face with G1/G2 tangency! Otherwise `fill.Add(edge, GeomAbs_C0)`.
  - Add every point in `constraint_points` via `fill.Add(gp_Pnt(*pt))`.
  - Call `fill.Build()` and return `fill.Shape()`.
- **`make_ruled_surface` / `make_extruded_surface` / `make_revolved_surface` / `make_planar_surface`**:
  - `BRepFill.Shell_s(wire_a, wire_b)` (or `BRepFill.Face_s` for single-edge wires).
  - `BRepPrimAPI_MakePrism(wire, gp_Vec(gp_Dir(*direction)) * distance, True).Shape()`.
  - `BRepPrimAPI_MakeRevol(wire, gp_Ax1(...), clamped_angle, True).Shape()`.
  - `make_planar_surface`: wraps `make_face(outer, holes)` as a `ShapeId`.
- **`sew_shapes`**:
  - `sewer = BRepBuilderAPI_Sewing(tolerance)`.
  - Add each shape (`sewer.Add(...)`), call `sewer.Perform()`, get `sewed = sewer.SewedShape()`.
  - If `make_solid`:
    - Extract shell(s) via `_subshapes(sewed, "shell")`; require at least one closed shell (`BRep_Tool.IsClosed_s(shell)`), else raise `KernelError("NON_MANIFOLD", "sew_shapes", "Sewed shell is not closed (free edges remain)")`.
    - Construct `BRepBuilderAPI_MakeSolid(shell)` -> run `ShapeFix_Solid(solid).Perform()` to guarantee positive outward volume (reversing if volume < 0).
    - Verify positive volume and `BRepCheck_Analyzer(solid).IsValid()`.

### 3. `cad/dsl/surfaces.py`
```python
@dataclass(frozen=True)
class Surface:
    shape_id: ShapeId
    name: str = ""

    @classmethod
    def bspline(cls, poles: Sequence[Sequence[Vec3]], *, u_degree: int = 3, v_degree: int = 3, weights=None, u_periodic=False, v_periodic=False) -> Surface: ...
    @classmethod
    def interpolate(cls, points: Sequence[Sequence[Vec3]], *, tolerance: float = 1e-4) -> Surface: ...
    @classmethod
    def bezier(cls, poles: Sequence[Sequence[Vec3]], *, weights=None) -> Surface: ...
    @classmethod
    def coons(cls, boundaries: Sequence[Wire3D | Sketch | WireId], *, style: CoonsStyle = "coons") -> Surface: ...
    @classmethod
    def filling(cls, boundaries: Sequence[Wire3D | Sketch | WireId], *, continuity: FillingContinuity = "g0", support_faces=(), constraint_points=(), degree: int = 3) -> Surface: ...
    @classmethod
    def ruled(cls, wire_a: Wire3D | Sketch | WireId, wire_b: Wire3D | Sketch | WireId) -> Surface: ...
    @classmethod
    def planar(cls, sketch: Sketch) -> Surface: ...
    @classmethod
    def extrude(cls, wire: Wire3D | Sketch | WireId, direction: Vec3, distance: float) -> Surface: ...
    @classmethod
    def revolve(cls, wire: Wire3D | Sketch | WireId, axis_origin: Vec3, axis_dir: Vec3, angle_deg: float = 360.0) -> Surface: ...

    def thicken(self, thickness: float, *, symmetric: bool = False, join: OffsetJoin = "arc") -> Part: ...
    @classmethod
    def sew_to_solid(cls, surfaces: Sequence[Surface], *, tolerance: float = 1e-4) -> Part: ...
    @classmethod
    def sew(cls, surfaces: Sequence[Surface], *, tolerance: float = 1e-4) -> Surface: ...
    def area(self) -> float: ...
    def bbox(self) -> BBox: ...
    def transform(self, matrix: Mat4) -> Surface: ...
    def mirror(self, plane: Plane) -> Surface: ...
```

## Verification & Tests (`tests/test_surfaces_and_sewing.py`)

- **BSpline / Interpolate / Bezier + Thicken**:
  - Build a `4×4` curved saddle grid `z = 0.02 * (x^2 - y^2)` via `Surface.interpolate()`, verify `surface.area() > flat_area`, and thicken by `2.0 mm` (`surface.thicken(2.0)`) into a valid closed manifold `Part` (`validate().valid == True`, `volume ≈ area * 2.0`).
  - Build a rational Bezier patch (`Surface.bezier`) and thicken into a valid closed solid.
- **Coons & N-sided Filling**:
  - Build a 4-sided warped dome patch via `Surface.coons()` and via `Surface.filling(..., constraint_points=[(5, 5, 3)])`; verify the filled surface passes within `1e-2 mm` of `(5, 5, 3)` and thickens into a valid manifold solid.
  - Build a 5-sided (pentagonal non-planar) patch via `Surface.filling()` and verify positive area & valid thickening.
- **Sew to Solid**:
  - Construct all 6 faces of a `10×20×30` box (or a box with a curved NURBS top lid!) as separate `Surface` objects (planar + interpolated curved lid), call `Surface.sew_to_solid(faces)`, and verify `validate().valid == True`, `is_closed_manifold == True`, `solid_count == 1`, and exact analytical volume!
  - Attempting `sew_to_solid` with a missing face (open shell) raises `KernelError("NON_MANIFOLD", ...)`.
- **Ruled / Extruded / Revolved Surface**:
  - `Surface.ruled(bottom_wire, twisted_top_wire).thicken(1.5)` builds a valid twisted blade solid.
- **Manifold Fallback & No Kernel Leak**:
  - `ManifoldKernel` raises `KernelError("UNSUPPORTED_OP", ...)` cleanly.
  - `cad/dsl/surfaces.py` contains zero `OCP` or `manifold3d` imports.

## Acceptance Criteria

```bash
uv run pytest tests/test_surfaces_and_sewing.py tests/test_kernel_occt.py tests/test_kernel_manifold.py tests/test_dsl.py -v
uv run ruff check cad/kernel/_occt_surfaces.py cad/kernel/protocol.py cad/kernel/occt.py cad/kernel/manifold.py cad/kernel/adapters.py cad/dsl/surfaces.py cad/dsl/__init__.py tests/test_surfaces_and_sewing.py
```

## Out of Scope

- Do NOT modify `cad/runtime/*`, `cad/cli.py`, or `viewer/*`.
- Do NOT implement fuzzy booleans, face splitting, or shape healing (`T023`).
