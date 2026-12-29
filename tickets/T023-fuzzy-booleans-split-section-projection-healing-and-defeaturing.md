# T023: Fuzzy Booleans, General Splitter, Sectioning, Projection/Wrap/Emboss, Shape Healing & Defeaturing

**Dependencies:** T020, T021 (OCCT Coverage Wave 6 — parallel with T022)

## Scope

Expose OCCT's high-leverage boolean, topology-splitting, projection/wrapping, shape-healing, and defeaturing algorithms so agents can robustly handle tangent geometry, split multi-body parts, slice cross-sections, wrap sketches onto cylinders, repair imported STEP models, and simplify/re-edit existing B-Rep features:

1. **Fuzzy Booleans, Gluing, Parallelism & Same-Domain Simplification**:
   - Extend `Kernel.boolean()` with backward-compatible optional kwargs: `fuzzy_tol: float = 0.0` (`SetFuzzyValue`), `glue: Literal["off", "shift", "full"] = "off"` (`BOPAlgo_GlueOff`/`GlueShift`/`GlueFull`), `simplify: bool = False` (`SimplifyResult`), and enable `SetRunParallel(True)` in `OcctKernel`.
2. **General Fuse / Splitter (`split`)**:
   - Partition a solid or face by one or more planes or tool shapes via `BRepAlgoAPI_Splitter`, returning individual sub-solids (`list[ShapeId]`) or the partitioned shape (preserving face splits for parting lines, multi-material regions, and localized loads).
3. **Exact B-Rep Sectioning / Slicing (`section`)**:
   - Slice a shape by a `Plane` or tool `ShapeId` via `BRepAlgoAPI_Section`, returning exact 3D section wire handles (`list[WireId]`) plus a planar cross-section summary (total area, loop count, and sampled 2D polylines when slicing by a `Plane`).
4. **Wire Projection, Face Imprint & Cylindrical Wrap / Emboss**:
   - `project_wire(wire, target, direction=None)`: directional projection onto curved faces/solids via `BRepProj_Projection`, or closest normal projection via `BRepOffsetAPI_NormalProjection` when `direction is None`.
   - `imprint(shape, wire, direction=None)`: projects `wire` onto `shape` and splits the target face(s) cleanly via `BRepFeat_SplitShape` / `BRepAlgoAPI_Splitter`.
   - `wrap_cylinder(curves, radius, plane, *, depth=0.0, emboss=True)`: maps 2D `(x, y)` sketch curves onto `(theta = x / radius, z = y)` on a `Geom_CylindricalSurface` (`Geom2d_*` + `BRepLib.BuildCurves3d_s`) -> creates curved cylindrical face(s), optionally thickens radially outward (`emboss=True`) or inward (`emboss=False`) by `depth` into a solid tool ready for boolean emboss/deboss/slot cuts on shafts, barrels, and drums!
5. **Shape Healing & Simplification (`heal`)**:
   - Run `ShapeFix_Shape` (+ optional `ShapeFix_FixSmallFace`, `ShapeFix_Solid`, `BRepBuilderAPI_Sewing`, and `ShapeUpgrade_UnifySameDomain`) to clean coplanar/co-cylindrical split faces, micro-edges, and imported STEP defects.
6. **Direct Feature Removal / Defeaturing (`defeature`)**:
   - Remove selected faces (fillets, holes, bosses, pockets) via `BRepAlgoAPI_Defeaturing` (smoke-tested in OCP 8.0.1.2!), extending neighboring faces cleanly to restore a simplified valid manifold solid.

## Files to Create / Modify

- `cad/kernel/_occt_bop.py` (create — owns OCCT fuzzy booleans, splitter, section, projection/imprint/wrap, healing, and defeaturing implementations)
- `cad/kernel/protocol.py` (modify — add `SectionResult`, extend `boolean()` optional kwargs, add `split`, `section`, `project_wire`, `imprint`, `wrap_cylinder`, `heal`, `defeature`, add `fuzzy_booleans: bool = False`, `defeaturing: bool = False` on `KernelCapabilities`)
- `cad/kernel/occt.py` (modify — thin delegation to `_occt_bop.py`, update `capabilities()`)
- `cad/kernel/manifold.py` (modify — accept new `boolean()` kwargs with defaults; raise `KernelError("UNSUPPORTED_OP", ...)` for `split` (or implement plane-split!), `section`, `project_wire`, `imprint`, `wrap_cylinder`, `heal`, `defeature`, and non-zero `fuzzy_tol`)
- `cad/kernel/adapters.py` (modify — forward new methods and kwargs)
- `cad/dsl/part.py` (modify — extend `union`/`cut`/`intersect` with `fuzzy_tol`/`simplify`; add `Part.split()`, `Part.section()`, `Part.imprint()`, `Part.emboss_cylinder()`, `Part.heal()`, `Part.defeature()`)
- `cad/dsl/__init__.py` (modify — export `SectionResult`)
- `tests/test_bop_heal_defeature.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/kernel/protocol.py`
```python
GlueMode = Literal["off", "shift", "full"]

@dataclass(frozen=True)
class SectionResult:
    wires: tuple[WireId, ...]
    polylines: tuple[tuple[Vec3, ...], ...]   # discretized 3D polylines in mm
    total_length: float
    planar_area: float | None = None          # exact area when closed loops lie on section plane

class Kernel(Protocol):
    def boolean(
        self,
        op: Literal["union", "cut", "intersect"],
        target: ShapeId,
        tools: Sequence[ShapeId],
        *,
        fuzzy_tol: float = 0.0,
        glue: GlueMode = "off",
        simplify: bool = False,
    ) -> ShapeId: ...

    def split(
        self,
        target: ShapeId,
        tools: Sequence[ShapeId | Plane],
        *,
        fuzzy_tol: float = 0.0,
        keep_merged: bool = False,
    ) -> list[ShapeId]:
        """Split target by plane(s) or shape(s). Returns list of sub-solids (or [merged_shape] if keep_merged=True)."""
        ...

    def section(
        self,
        shape: ShapeId,
        tool: Plane | ShapeId,
        *,
        approximate: bool = True,
        deflection: float = 0.05,
    ) -> SectionResult: ...

    def project_wire(
        self,
        wire: WireId,
        target: ShapeId,
        *,
        direction: Vec3 | None = None,
    ) -> list[WireId]: ...

    def imprint(
        self,
        shape: ShapeId,
        wire: WireId,
        *,
        direction: Vec3 | None = None,
        fuzzy_tol: float = 0.0,
    ) -> ShapeId: ...

    def wrap_cylinder(
        self,
        curves: Sequence[Curve2D],
        radius: float,
        plane: Plane,
        *,
        depth: float = 0.0,
        outward: bool = True,
    ) -> ShapeId:
        """Map closed 2D curves (x=arc_length, y=axial_z) onto cylinder of given radius about plane.normal.
        If depth == 0 returns cylindrical face; if depth > 0 thickens radially into a solid."""
        ...

    def heal(
        self,
        shape: ShapeId,
        *,
        unify_same_domain: bool = True,
        fix_small_faces: bool = True,
        sew: bool = False,
        tolerance: float = 1e-4,
    ) -> ShapeId: ...

    def defeature(
        self,
        shape: ShapeId,
        faces: Sequence[FaceId],
        *,
        fuzzy_tol: float = 0.0,
    ) -> ShapeId: ...
```

### 2. `cad/kernel/_occt_bop.py` (Verified OCP 8.0.1.2 Implementation)
- **Fuzzy booleans**:
  - `builder.SetRunParallel(True)`
  - If `fuzzy_tol > 0`: `builder.SetFuzzyValue(fuzzy_tol)`
  - Map `glue` to `BOPAlgo_GlueOff`, `BOPAlgo_GlueShift`, `BOPAlgo_GlueFull` via `builder.SetGlue(...)`
  - After `builder.Build()`: if `simplify`: call `builder.SimplifyResult(True, True, 1e-5)` (or `ShapeUpgrade_UnifySameDomain`).
- **`split`**:
  - Convert any `Plane` tool into a large planar `TopoDS_Face` exceeding `target`'s bounding box diagonal (`BRepBuilderAPI_MakeFace(gp_Pln(_frame(plane)), -span, span, -span, span).Face()`).
  - Run `BRepAlgoAPI_Splitter()` with `SetArguments`, `SetTools`, `SetNonDestructive(True)`, `SetRunParallel(True)`, optional `SetFuzzyValue(fuzzy_tol)`, `Build()`.
  - If `keep_merged`: return `[self._store(splitter.Shape())]`.
  - Otherwise return `[self._store(s) for s in _subshapes(splitter.Shape(), "solid")]` sorted deterministically by centroid.
- **`section`**:
  - Convert `Plane` tool to `gp_Pln(_frame(plane))` -> `BRepAlgoAPI_Section(base, pln, False)` (or `BRepAlgoAPI_Section(base, tool_shape, False)`).
  - Call `sec.Approximation(approximate)`, `sec.Build()`.
  - Assemble edges from `sec.Shape()` into connected wires using `ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(...)` (or `BRepBuilderAPI_MakeWire` chains), discretize polylines via `GCPnts_TangentialDeflection`, compute `total_length` via `BRepGProp.LinearProperties_s`, and when `tool` is a `Plane` and wires are closed, compute `planar_area` via `BRepBuilderAPI_MakeFace` + `BRepGProp.SurfaceProperties_s`.
- **`project_wire` & `imprint`**:
  - If `direction is not None`: `proj = BRepProj_Projection(wire, target, gp_Dir(*direction))`, iterate `while proj.More(): wires.append(proj.Current()); proj.Next()`.
  - If `direction is None`: `proj = BRepOffsetAPI_NormalProjection(target); proj.Add(wire); proj.Build()`, collect wires from `proj.Projection()`.
  - For `imprint`: project wire onto `shape`, then run `BRepAlgoAPI_Splitter` with `Arguments=[shape]` and `Tools=projected_wires` (keeping the merged imprinted solid with split faces!).
- **`wrap_cylinder`**:
  - Construct `cyl = Geom_CylindricalSurface(_frame(plane), radius)`.
  - Convert each `Curve2D` (`Line2D`, `Arc2D`, `Circle2D`, `Spline2D`) into a `Geom2d_Curve` in `(u = x / radius, v = y)` UV parameter space (using `Geom2d_Line` + `Geom2d_TrimmedCurve`, `Geom2d_Circle`, `Geom2dAPI_PointsToBSpline`), create pcurve edge `BRepBuilderAPI_MakeEdge(c2d, cyl).Edge()`, call `BRepLib.BuildCurves3d_s(edge)`, assemble closed wire, and construct face `BRepBuilderAPI_MakeFace(cyl, wire, True)` (ensuring positive orientation).
  - If `depth > 0`: thicken radially via `BRepOffset_MakeOffset` (`Thickening=True`, offset `+depth` if `outward` else `-depth`, or slightly overlap inner cylinder by `1e-2` when boolean-fusing/cutting).
- **`heal`**:
  - Optional `BRepBuilderAPI_Sewing(tolerance)` when `sew=True`.
  - Run `ShapeFix_Shape(work)` (`SetPrecision(tolerance)`, `Perform()`).
  - Optional `ShapeFix_FixSmallFace` when `fix_small_faces=True`.
  - Optional `ShapeUpgrade_UnifySameDomain(work, True, True, True)` (`Build()`).
  - Re-verify solids via `ShapeFix_Solid` so outward orientation is preserved.
- **`defeature`**:
  - `builder = BRepAlgoAPI_Defeaturing()`, `SetShape(base)`, `AddFaceToRemove(f)` for each selected face, optional `SetFuzzyValue(fuzzy_tol)`, `SetRunParallel(True)`, `Build()`.
  - Validate `builder.IsDone()` and return `self._feature(builder, [base])` (with full provenance history!).

### 3. `cad/dsl/part.py`
```python
def union(self, *others: Part, fuzzy_tol: float = 0.0, glue: GlueMode = "off", simplify: bool = False) -> Part: ...
def cut(self, *others: Part, fuzzy_tol: float = 0.0, glue: GlueMode = "off", simplify: bool = False) -> Part: ...
def intersect(self, *others: Part, fuzzy_tol: float = 0.0, glue: GlueMode = "off", simplify: bool = False) -> Part: ...

def split(self, *tools: Part | Plane, fuzzy_tol: float = 0.0, keep_merged: bool = False) -> list[Part]: ...
def section(self, tool: Plane | Part, *, approximate: bool = True) -> SectionResult: ...
def imprint(self, wire: Sketch | Wire3D | WireId, *, direction: Vec3 | None = None, fuzzy_tol: float = 0.0) -> Part: ...
@classmethod
def wrap_cylinder(cls, sketch: Sketch, radius: float, plane: Plane = _XY, *, depth: float = 0.0, outward: bool = True) -> Part: ...
def emboss_cylinder(self, sketch: Sketch, radius: float, depth: float, plane: Plane = _XY, *, deboss: bool = False) -> Part: ...
def heal(self, *, unify_same_domain: bool = True, fix_small_faces: bool = True, sew: bool = False, tolerance: float = 1e-4) -> Part: ...
def defeature(self, faces: Selection, *, fuzzy_tol: float = 0.0) -> Part: ...
```

## Verification & Tests (`tests/test_bop_heal_defeature.py`)

- **Fuzzy Boolean & Simplify**:
  - Fuse two boxes separated by a `5e-4 mm` micro-gap with `fuzzy_tol=1e-3, simplify=True`: produces a single valid solid (`solid_count == 1`) with 6 unified planar faces (instead of 10+ coplanar split faces!).
- **Split**:
  - `Part.box(10, 10, 10).split(Plane.xy(z=4.0))` returns 2 valid manifold solids with exact volumes `400.0` and `600.0`.
  - `keep_merged=True` returns 1 part with split side faces.
- **Section**:
  - `Part.cylinder(5, 20).section(Plane.xy(z=10.0))` returns 1 closed wire with `total_length ≈ 10*pi` and `planar_area ≈ 25*pi` within `< 1e-3`.
- **Project & Imprint**:
  - Project a 2D circular sketch onto a cylindrical body along `Y`: `project_wire` returns valid 3D curved wire(s), and `imprint()` splits the cylindrical face so `len(part.faces())` increases while volume remains identical (`validate().valid == True`).
- **Cylindrical Wrap & Emboss**:
  - `Part.cylinder(10, 20).emboss_cylinder(Sketch().rect(6, 4, center=(0, 10)), radius=10, depth=1.5)` produces a valid manifold solid whose volume increases by exact cylindrical shell wedge volume $\frac{6}{10} \cdot \frac{(11.5^2 - 10^2)}{2} \cdot 4$ within `< 1%`!
  - `deboss=True` cleanly cuts an engraved pocket into the cylinder wall.
- **Shape Healing**:
  - Two fused coplanar boxes (producing extra seam faces) run through `.heal(unify_same_domain=True)` reduce cleanly to 6 planar faces with identical volume and `validate().valid == True`.
- **Defeaturing**:
  - Box (`10×20×30`) with a through-hole (`r=2`): `part.defeature(part.faces().cylindrical())` restores the exact `6000.0 mm³` box with 6 faces!
  - Box with filleted top edges: `part.defeature(part.faces().cylindrical())` removes the fillets and restores sharp `10×20×30` box volume!
- **Manifold Fallback**:
  - `ManifoldKernel` raises `KernelError("UNSUPPORTED_OP", ...)` for unsupported BOP/healing/defeaturing ops without breaking existing `boolean()` calls.

## Acceptance Criteria

```bash
uv run pytest tests/test_bop_heal_defeature.py tests/test_kernel_occt.py tests/test_kernel_manifold.py tests/test_dsl.py -v
uv run ruff check cad/kernel/_occt_bop.py cad/kernel/protocol.py cad/kernel/occt.py cad/kernel/manifold.py cad/kernel/adapters.py cad/dsl/part.py cad/dsl/__init__.py tests/test_bop_heal_defeature.py
```

## Out of Scope

- Do NOT implement 2D HLR projections (`T025`) or IGES/STL/BREP I/O (`T026`).
