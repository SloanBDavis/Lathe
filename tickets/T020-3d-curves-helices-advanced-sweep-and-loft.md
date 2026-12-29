# T020: 3D Curves, Helices, Torus/Wedge Primitives, Advanced Pipe/Sweep, Guide-Curve Loft & ISO Threads

**Dependencies:** T018, T019 (OCCT Coverage Wave 5)

## Scope

Unlock OCCT's full 2D/3D curve, primitive, multi-section pipe/sweep, guide-curve loft, and helical thread modeling stack behind Lathe's kernel-agnostic `Kernel` protocol:

1. **Missing 2D Curves & 3D Primitives**:
   - Add `Ellipse2D` and `Bezier2D` to `Curve2D`, plus optional `tangents` (`start_tangent`, `end_tangent`) on `Spline2D` (`GeomAPI_Interpolate`).
   - Add `make_torus` (`BRepPrimAPI_MakeTorus`) and `make_wedge` (`BRepPrimAPI_MakeWedge`) primitives.
2. **3D Curves & Non-Planar 3D Wires (`make_wire_3d`)**:
   - Add typed 3D curve descriptors (`Line3D`, `Arc3D`, `Circle3D`, `Ellipse3D`, `Spline3D`, `Bezier3D`, `Helix3D`) supporting both cylindrical and tapered conical helices (left- or right-handed) built analytically via `Geom2d_Line` on `Geom_CylindricalSurface` / `Geom_ConicalSurface` + `BRepLib.BuildCurves3d_s`.
   - Expose fluent `Wire3D` builder in `cad/dsl/curves3d.py`.
3. **Industrial Sweep / Pipe (`BRepOffsetAPI_MakePipeShell`)**:
   - Upgrade `Kernel.sweep()` with optional backward-compatible kwargs: `profiles: FaceId | WireId | Sequence[FaceId | WireId]`, `mode` (`"corrected_frenet"`, `"frenet"`, `"fixed"`, `"fixed_binormal"`), `binormal`, `aux_spine`, `aux_contact` (`"none"`, `"contact"`, `"contact_on_border"`), `transition` (`"transformed"`, `"round"`, `"right"`), `make_solid: bool = True`, and `scale_law: Sequence[tuple[float, float]] | None = None` (`Law_Interpol`).
4. **Guide-Curve & Continuity-Controlled Loft (`BRepOffsetAPI_ThruSections` + `BRepOffsetAPI_MakePipeShell`)**:
   - Upgrade `Kernel.loft()` with optional `guides: Sequence[WireId] = ()`, `continuity: Literal["c0", "g1", "c1", "g2", "c2"] = "c2"`, `smoothing: bool = False`, `check_compatibility: bool = True`, `start_vertex: Vec3 | None = None`, `end_vertex: Vec3 | None = None`, and `solid: bool = True`.
   - Update `OcctKernel.capabilities()` to set `loft_with_guides=True` and `curves_3d=True`.
5. **Opt-In 3D Modeled ISO Metric Threads (`cad/dsl/curves3d.py` + `Part.thread()`)**:
   - Build real ISO 68-1 60° triangular external/internal thread geometry swept along a `Helix3D` with fixed-binormal/auxiliary spine orientation and optional lead-in/lead-out chamfer, reusing `ISO_METRIC_FASTENERS` from `T018`.

## Files to Create / Modify

- `cad/kernel/_occt_curves.py` (create — owns all new OCCT 2D/3D curve, helix, torus/wedge, `MakePipeShell`, and guide-loft implementations)
- `cad/kernel/protocol.py` (modify — add `Ellipse2D`, `Bezier2D`, `Curve3D` dataclasses, `make_wire_3d`, `make_torus`, `make_wedge`, extend `sweep`/`loft` optional kwargs, add `curves_3d: bool = False` on `KernelCapabilities`)
- `cad/kernel/occt.py` (modify — thin delegation to `_occt_curves.py`, update `capabilities()`)
- `cad/kernel/manifold.py` (modify — accept new optional kwargs or raise `KernelError("UNSUPPORTED_OP", ...)` for unsupported 3D curves/advanced sweep/guide loft/torus/wedge)
- `cad/kernel/adapters.py` (modify — forward new methods & optional kwargs)
- `cad/dsl/curves3d.py` (create — `Wire3D` fluent builder + `make_iso_thread` helper)
- `cad/dsl/sketch.py` (modify — add `Sketch.ellipse()`, `Sketch.bezier()`, optional tangent args on `Sketch.spline()`)
- `cad/dsl/part.py` (modify — add `Part.torus()`, `Part.wedge()`, `Part.thread()`, extend `Part.sweep()` and `Part.loft()` to accept `Wire3D` and new kwargs)
- `cad/dsl/__init__.py` (modify — export `Wire3D`, `Ellipse2D`, `Bezier2D`, `Line3D`, `Arc3D`, `Circle3D`, `Ellipse3D`, `Spline3D`, `Bezier3D`, `Helix3D`, `Curve3D`)
- `tests/test_curves3d_sweep_loft.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/kernel/protocol.py`
```python
@dataclass(frozen=True)
class Ellipse2D:
    center: tuple[float, float]
    major_radius: float
    minor_radius: float
    rotation_rad: float = 0.0
    start_rad: float = 0.0
    end_rad: float = math.tau

@dataclass(frozen=True)
class Bezier2D:
    control_points: Sequence[tuple[float, float]]
    weights: Sequence[float] | None = None

# Extend Spline2D with backward-compatible optional tangents:
@dataclass(frozen=True)
class Spline2D:
    points: Sequence[tuple[float, float]]
    closed: bool = False
    start_tangent: tuple[float, float] | None = None
    end_tangent: tuple[float, float] | None = None

Curve2D = Line2D | Arc2D | Circle2D | Ellipse2D | Spline2D | Bezier2D

# --- 3D space curves (world coords, mm, radians) ---
@dataclass(frozen=True)
class Line3D:
    start: Vec3
    end: Vec3

@dataclass(frozen=True)
class Arc3D:
    start: Vec3
    mid: Vec3
    end: Vec3

@dataclass(frozen=True)
class Circle3D:
    plane: Plane
    radius: float

@dataclass(frozen=True)
class Ellipse3D:
    plane: Plane
    major_radius: float
    minor_radius: float
    start_rad: float = 0.0
    end_rad: float = math.tau

@dataclass(frozen=True)
class Spline3D:
    points: Sequence[Vec3]
    closed: bool = False
    start_tangent: Vec3 | None = None
    end_tangent: Vec3 | None = None

@dataclass(frozen=True)
class Bezier3D:
    control_points: Sequence[Vec3]
    weights: Sequence[float] | None = None

@dataclass(frozen=True)
class Helix3D:
    pitch: float
    height: float
    radius: float
    plane: Plane = Plane.xy()
    top_radius: float | None = None   # if set != radius, conical spiral
    left_handed: bool = False
    start_angle_rad: float = 0.0

Curve3D = Line3D | Arc3D | Circle3D | Ellipse3D | Spline3D | Bezier3D | Helix3D
```
- Add to `Kernel` protocol:
  ```python
  def make_wire_3d(self, curves: Sequence[Curve3D]) -> WireId: ...
  def make_torus(
      self,
      major_radius: float,
      minor_radius: float,
      plane: Plane,
      angle_rad: float = math.tau,
  ) -> ShapeId: ...
  def make_wedge(
      self,
      dx: float,
      dy: float,
      dz: float,
      xmin: float,
      zmin: float,
      xmax: float,
      zmax: float,
      plane: Plane,
  ) -> ShapeId: ...
  def sweep(
      self,
      profile: FaceId | WireId | Sequence[FaceId | WireId],
      path: WireId,
      *,
      mode: Literal["corrected_frenet", "frenet", "fixed", "fixed_binormal"] = "corrected_frenet",
      binormal: Vec3 | None = None,
      aux_spine: WireId | None = None,
      aux_contact: Literal["none", "contact", "contact_on_border"] = "none",
      transition: Literal["transformed", "round", "right"] = "transformed",
      scale_law: Sequence[tuple[float, float]] | None = None,
      make_solid: bool = True,
  ) -> ShapeId: ...
  def loft(
      self,
      profiles: Sequence[WireId | FaceId],
      ruled: bool = False,
      *,
      guides: Sequence[WireId] = (),
      continuity: Literal["c0", "g1", "c1", "g2", "c2"] = "c2",
      smoothing: bool = False,
      check_compatibility: bool = True,
      start_vertex: Vec3 | None = None,
      end_vertex: Vec3 | None = None,
      solid: bool = True,
  ) -> ShapeId: ...
  ```
- Extend `KernelCapabilities` (at the end, with defaults for backward compatibility):
  ```python
  curves_3d: bool = False
  ```

### 2. `cad/kernel/_occt_curves.py` (Verified OCP 8.0.1.2 Implementation)
- **2D curves**:
  - `Ellipse2D`: construct `gp_Elips(axes, major_radius, minor_radius)` (validating `major_radius >= minor_radius > 0`), full curve via `BRepBuilderAPI_MakeEdge(elips)` or trimmed arc via `GC_MakeArcOfEllipse(elips, start_rad, end_rad, True)`.
  - `Bezier2D`: `Array1_gp_Pnt` (+ optional `Array1_double` weights) -> `Geom_BezierCurve` -> `BRepBuilderAPI_MakeEdge`.
  - `Spline2D` with tangents: `HArray1_gp_Pnt` -> `GeomAPI_Interpolate(pts, closed, 1e-7)` -> `.Load(gp_Vec(...), gp_Vec(...))` -> `.Perform()`.
- **3D curves & `make_wire_3d`**:
  - `Helix3D`: validate `pitch > 0`, `height > 0`, `radius > 0`, `turns = height / pitch`.
    - Cylindrical (`top_radius is None` or `abs(top_radius - radius) < 1e-9`): `Geom_CylindricalSurface(frame, radius)`, `sign = -1.0 if left_handed else 1.0`, `Geom2d_Line(gp_Pnt2d(start_angle_rad, 0.0), gp_Dir2d(sign * math.tau, pitch))`, trim to `turns * math.hypot(math.tau, pitch)`, `BRepBuilderAPI_MakeEdge(seg2d, cyl).Edge()`, then `BRepLib.BuildCurves3d_s(edge)`.
    - Conical (`top_radius != radius`): compute half-angle `alpha = math.atan2(top_radius - radius, height)`, construct `Geom_ConicalSurface(frame, alpha, radius)` (clamping `radius >= 1e-6`), map 2D line along `(sign * tau, hypot(top_radius - radius, height) / turns)`, `BRepBuilderAPI_MakeEdge` + `BRepLib.BuildCurves3d_s`.
  - Assemble edges sequentially with `BRepBuilderAPI_MakeWire` and validate `wire.IsDone()`.
- **`make_torus` / `make_wedge`**:
  - `BRepPrimAPI_MakeTorus(_frame(plane).Ax2(), major_radius, minor_radius, angle_rad)` (validate `major_radius > minor_radius > 0`, `0 < angle_rad <= 2*pi`).
  - `BRepPrimAPI_MakeWedge(_frame(plane).Ax2(), dx, dy, dz, xmin, zmin, xmax, zmax)` (validate `dx, dy, dz > 0`, `xmin <= xmax`, `zmin <= zmax`).
- **Advanced `sweep` (`BRepOffsetAPI_MakePipeShell`)**:
  - Extract outer wire(s) from `FaceId` or `WireId`.
  - Configure `pipe = BRepOffsetAPI_MakePipeShell(spine_wire)`:
    - `mode == "corrected_frenet"` -> `pipe.SetMode(False)`
    - `mode == "frenet"` -> `pipe.SetMode(True)`
    - `mode == "fixed"` -> `pipe.SetMode(_frame_of_first_profile.Ax2())`
    - `mode == "fixed_binormal"` -> require `binormal`, call `pipe.SetMode(gp_Dir(*binormal))`
    - If `aux_spine is not None`: map `aux_contact` to `BRepFill_NoContact` / `BRepFill_Contact` / `BRepFill_ContactOnBorder` and call `pipe.SetMode(aux_wire, True, contact_enum)`.
    - Map `transition` to `BRepBuilderAPI_Transformed` / `BRepBuilderAPI_RoundCorner` / `BRepBuilderAPI_RightCorner` via `pipe.SetTransitionMode(...)`.
    - If `scale_law` is provided: build `Law_Interpol` from `Array1_gp_Pnt2d` (`(u_norm, scale)`) and call `pipe.SetLaw(profile_wire, law, ...)`.
    - Add each profile wire via `pipe.Add(wire, False, False)`.
    - Call `pipe.Build()`; if `make_solid`: call `pipe.MakeSolid()`.
    - Preserve fast-path compatibility when `profile` is a planar `FaceId` with inner holes (sweep outer + sweep each hole and cut, or pipe-shell outer minus hole pipes!).
- **Advanced `loft`**:
  - When `guides` is empty: configure `BRepOffsetAPI_ThruSections(solid, ruled)` with `SetContinuity(geom_abs_enum)`, `SetSmoothing(smoothing)`, `CheckCompatibility(check_compatibility)`, optional `AddVertex(BRepBuilderAPI_MakeVertex(gp_Pnt(*v)).Vertex())` before first / after last wire.
  - When `guides` is non-empty (1 guide spine): use `BRepOffsetAPI_MakePipeShell(guides[0])` with all profile wires added along the spine (`Add(wire)`), `SetMode(False)`, `Build()`, and `MakeSolid()` if `solid=True`. When 2 guides are provided, use `guides[0]` as spine and `guides[1]` as `auxiliary_spine` with `BRepFill_ContactOnBorder`!

### 3. `cad/kernel/manifold.py` & `cad/kernel/adapters.py`
- `ManifoldKernel`:
  - `make_wire_3d`, `make_torus`, `make_wedge`: raise `KernelError("UNSUPPORTED_OP", op, "Not supported by ManifoldKernel")`.
  - `make_wire`: if `Ellipse2D` or `Bezier2D` is passed, either sample cleanly in `_sample()` (straightforward 64-segment ellipse / de Casteljau Bezier!) or raise `KernelError("UNSUPPORTED_OP", ...)`.
  - `sweep` / `loft`: accept the new optional keyword arguments with their defaults; if any non-default advanced option (`guides`, `aux_spine`, `scale_law`, `start_vertex`, `end_vertex`, multi-profile sweep, non-default `mode`) is requested, raise `KernelError("UNSUPPORTED_OP", op, ...)`.
- `_NativeAdapter`: forward all new methods and optional kwargs cleanly.

### 4. `cad/dsl/curves3d.py`, `cad/dsl/sketch.py`, `cad/dsl/part.py`
- `Wire3D` fluent builder:
  ```python
  class Wire3D:
      def move_to(self, x: float, y: float, z: float) -> Self: ...
      def line_to(self, x: float, y: float, z: float) -> Self: ...
      def arc_to(self, mid: Vec3, end: Vec3) -> Self: ...
      def spline(self, points: Sequence[Vec3], *, closed: bool = False, start_tangent: Vec3 | None = None, end_tangent: Vec3 | None = None) -> Self: ...
      def bezier(self, control_points: Sequence[Vec3], *, weights: Sequence[float] | None = None) -> Self: ...
      def circle(self, radius: float, plane: Plane = Plane.xy()) -> Self: ...
      def ellipse(self, major_radius: float, minor_radius: float, plane: Plane = Plane.xy(), start_deg: float = 0.0, end_deg: float = 360.0) -> Self: ...
      @classmethod
      def helix(cls, pitch: float, height: float, radius: float, *, plane: Plane = Plane.xy(), top_radius: float | None = None, left_handed: bool = False, start_angle_deg: float = 0.0) -> Wire3D: ...
      def close(self) -> Self: ...
      def to_wire(self) -> WireId: ...
  ```
- `Part`:
  - `Part.torus(major_radius, minor_radius, plane=_XY, angle_deg=360.0) -> Part`
  - `Part.wedge(dx, dy, dz, xmin, zmin, xmax, zmax, plane=_XY) -> Part`
  - `Part.sweep(profile_or_profiles: Sketch | Sequence[Sketch], path: Sketch | Wire3D, *, mode=..., binormal=..., aux_spine=..., aux_contact=..., transition=..., scale_law=..., make_solid=True) -> Part`
  - `Part.loft(profiles: Sequence[Sketch | Wire3D], ruled=False, *, guides: Sequence[Sketch | Wire3D] = (), continuity="c2", smoothing=False, check_compatibility=True, start_vertex=None, end_vertex=None, solid=True) -> Part`
  - `Part.thread(spec_or_pitch: str | float, length: float, *, diameter: float | None = None, internal: bool = False, left_handed: bool = False, clearance: float = 0.0, plane: Plane = _XY, lead_in_chamfer: bool = True) -> Part`
    - When `spec_or_pitch` is an ISO spec string (e.g. `"M6"`), looks up `nominal_d` and `pitch` from `ISO_METRIC_FASTENERS`.
    - Sweeps an exact truncated ISO 68-1 60° thread profile along `Wire3D.helix(...)` with `mode="fixed_binormal"` (`binormal=plane.normal`) and fuses/cuts cleanly with core cylinder.

## Verification & Tests (`tests/test_curves3d_sweep_loft.py`)

- **Primitives**:
  - `Part.torus(20, 5)` has exact analytical volume $2 \pi^2 R r^2 = 2 \pi^2 (20)(25)$ within `< 1e-3`, `valid=True`. Half-torus (`angle_deg=180`) has exact half volume.
  - `Part.wedge(10, 8, 6, 2, 1, 8, 5)` produces a valid manifold solid with exact expected volume.
- **2D Curves**:
  - `Sketch().ellipse(10, 5).extrude(4)` has exact volume $4 \pi (10)(5)$ within `< 1e-3`.
  - `Sketch().bezier(...)` and tangent-constrained `Sketch().spline(..., start_tangent=(1,0), end_tangent=(0,1))` extrude to valid closed manifold solids.
- **3D Curves & Helices**:
  - `Wire3D.helix(pitch=2.0, height=6.0, radius=10.0)` has exact analytical length $3 \sqrt{(2\pi \cdot 10)^2 + 2^2}$ within `< 1e-4`.
  - Conical spiral (`top_radius=5.0`) builds a valid 3D wire and sweeps a circular cross-section (`r=0.5`) into a valid manifold solid spring.
- **Advanced Sweep**:
  - 3D spline pipe with `mode="corrected_frenet"` vs `mode="fixed_binormal"` produces valid manifold solids; multi-section sweep from circular to square profile along a 3D arc produces a valid solid; `transition="round"` rounds a sharp 90° L-path corner cleanly.
- **Guide-Curve Loft & Apex**:
  - Loft between two circles guided by a curved 3D `Arc3D` guide spine produces a valid curved manifold solid whose CoM shifts along the guide curve.
  - Loft to `end_vertex=(0, 0, 20)` produces a valid pointed manifold solid.
- **ISO Metric Thread**:
  - `Part.thread("M8", length=10.0)` produces a valid, closed, manifold single-solid external thread whose bounding diameter matches `8.0 mm` (`±0.05 mm`) and passes `validate()`.
- **Manifold Fallback & No Kernel Leak**:
  - `ManifoldKernel` raises `KernelError` with `code == "UNSUPPORTED_OP"` for `make_wire_3d`, `make_torus`, `make_wedge`, and guide-loft.
  - `cad/dsl/curves3d.py` contains zero `OCP` or `manifold3d` imports.

## Acceptance Criteria

```bash
uv run pytest tests/test_curves3d_sweep_loft.py tests/test_kernel_occt.py tests/test_kernel_manifold.py tests/test_dsl.py -v
uv run ruff check cad/kernel/_occt_curves.py cad/kernel/protocol.py cad/kernel/occt.py cad/kernel/manifold.py cad/kernel/adapters.py cad/dsl/curves3d.py cad/dsl/sketch.py cad/dsl/part.py cad/dsl/__init__.py tests/test_curves3d_sweep_loft.py
```

## Out of Scope

- Do NOT implement variable-radius fillets, chamfers, 3D offsets, or surface thickening (`T021`).
- Do NOT implement freeform NURBS surface patches (`T022`) or fuzzy booleans/healing (`T023`).
