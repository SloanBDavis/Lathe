# T021: Variable-Radius Fillets, Distance-Angle Chamfers, Fillet Diagnostics, 3D Offset & Surface Thickening

**Dependencies:** T019 (OCCT Coverage Wave 5)

## Scope

Close every gap in OCCT's local dress-up, blending, thin-wall, and offset operations — and give the autonomous agent loop actionable per-edge diagnostics when a blend fails:

1. **Variable-Radius Fillets (`fillet_variable`)**:
   - Implement linear end-to-end variable fillets (`BRepFilletAPI_MakeFillet.Add(r1, r2, edge)`) and multi-station `(u_norm, radius)` variable fillets (`Add(Array1_gp_Pnt2d, edge)`), plus fillet cross-section shape (`"rational"`, `"quasi_angular"`, `"polynomial"` via `SetFilletShape(ChFi3d_*)`).
   - Fixes the existing capability discrepancy where `OcctKernel.capabilities().variable_fillet` was `True` without a callable API.
2. **Deterministic Asymmetric & Distance-Angle Chamfers**:
   - Add optional `ref_face: FaceId | None = None` to `chamfer()` so asymmetric `d1 != d2` chamfers deterministically measure `d1` along `ref_face` instead of picking an arbitrary adjacent face.
   - Add `chamfer_angle(shape, edges, distance, angle_rad, ref_face)` backed by `BRepFilletAPI_MakeChamfer.AddDA(distance, angle_rad, edge, face)`.
3. **Robust Partial-Failure Diagnostics for Fillets, Chamfers & Drafts**:
   - When `BRepFilletAPI_MakeFillet` or `BRepFilletAPI_MakeChamfer` fails (`not builder.IsDone()` or `NbFaultyContours() > 0`), inspect `FaultyContour(i)`, `StripeStatus(ic)` (`ChFiDS_ErrorStatus`), `NbEdges(ic)`, and `FaultyVertex(j)` to populate `KernelError.entity_ids` with the **exact failing `EdgeId`s** and include the OCCT error status name in `KernelError.message`.
   - When `BRepOffsetAPI_DraftAngle` fails, inspect `ProblematicShape()` to attach the offending `FaceId` / `EdgeId` to `KernelError.entity_ids`.
4. **3D Solid Offset (`offset_3d`) & Surface/Shell Thickening (`thicken`)**:
   - Add `offset_3d(shape, distance, *, join="arc", tolerance=1e-5)` backed by `BRepOffsetAPI_MakeOffsetShape` (`PerformByJoin`) for uniform positive/negative 3D solid offsetting (mold shrink/clearance skins).
   - Add `thicken(shape_or_face, thickness, *, symmetric=False, join="arc", tolerance=1e-4)` backed by `BRepOffset_MakeOffset(..., Mode=BRepOffset_Skin, Join=GeomAbs_*, Thickening=True)` (smoke-tested in OCP 8.0.1.2 on both planar and curved NURBS faces!).
5. **Shell & Draft Enhancements**:
   - Extend `shell()` with optional `join: Literal["arc", "intersection"] = "arc"` and `tolerance: float = 1e-5`.
   - Extend `extrude()` with optional `draft_angle_rad: float = 0.0` (drafted/tapered extrude via `BRepOffsetAPI_DraftAngle` on generated side faces or `BRepFeat_MakeDPrism`).

## Files to Create / Modify

- `cad/kernel/_occt_features.py` (create — owns OCCT variable fillet, DA chamfer, fault diagnostics, `offset_3d`, `thicken`, enhanced `shell`/`draft`)
- `cad/kernel/protocol.py` (modify — add `fillet_variable`, `chamfer_angle`, `offset_3d`, `thicken`; add optional `ref_face` on `chamfer`, `fillet_shape` on `fillet`, `join`/`tolerance` on `shell`, `draft_angle_rad` on `extrude`)
- `cad/kernel/occt.py` (modify — delegate to `_occt_features.py`)
- `cad/kernel/manifold.py` (modify — accept new optional kwargs with defaults; raise `KernelError("UNSUPPORTED_OP", ...)` for `fillet_variable`, `chamfer_angle`, `offset_3d`, `thicken`, non-default `join`/`fillet_shape`/`draft_angle_rad`)
- `cad/kernel/adapters.py` (modify — forward new methods and optional kwargs)
- `cad/dsl/part.py` (modify — add `Part.fillet_variable()`, `Part.chamfer_angle()`, `Part.offset_3d()`, `Part.thicken()`; extend `Part.fillet()`, `Part.chamfer()`, `Part.shell()`, `Part.extrude()`)
- `tests/test_advanced_fillets_offset.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/kernel/protocol.py`
```python
FilletShape = Literal["rational", "quasi_angular", "polynomial"]
OffsetJoin = Literal["arc", "intersection"]

class Kernel(Protocol):
    def extrude(
        self,
        face: FaceId,
        distance: float,
        symmetric: bool = False,
        *,
        draft_angle_rad: float = 0.0,
    ) -> ShapeId: ...

    def fillet(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        radius: float,
        *,
        fillet_shape: FilletShape = "rational",
    ) -> ShapeId: ...

    def fillet_variable(
        self,
        shape: ShapeId,
        edge_radii: Sequence[tuple[EdgeId, Sequence[tuple[float, float]]]],
        *,
        fillet_shape: FilletShape = "rational",
    ) -> ShapeId:
        """Variable-radius fillet. Each item is (edge_id, [(u_norm, radius), ...]) with u_norm in [0, 1]."""
        ...

    def chamfer(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        d1: float,
        d2: float | None = None,
        *,
        ref_face: FaceId | None = None,
    ) -> ShapeId: ...

    def chamfer_angle(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        distance: float,
        angle_rad: float,
        ref_face: FaceId,
    ) -> ShapeId: ...

    def shell(
        self,
        shape: ShapeId,
        open_faces: Sequence[FaceId],
        thickness: float,
        *,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-5,
    ) -> ShapeId: ...

    def offset_3d(
        self,
        shape: ShapeId,
        distance: float,
        *,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-5,
    ) -> ShapeId: ...

    def thicken(
        self,
        target: ShapeId | FaceId,
        thickness: float,
        *,
        symmetric: bool = False,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-4,
    ) -> ShapeId: ...
```

### 2. `cad/kernel/_occt_features.py` (Verified OCP 8.0.1.2 Implementation)
- **Fillet shape mapping**:
  - `"rational"` -> `ChFi3d_Rational`, `"quasi_angular"` -> `ChFi3d_QuasiAngular`, `"polynomial"` -> `ChFi3d_Polynomial`.
- **Variable fillet**:
  - Validate every `u_norm` is strictly increasing within `[0.0, 1.0]` and every `radius > 0` (at least 2 stations per edge).
  - If `len(stations) == 2` and `stations[0][0] == 0.0` and `stations[1][0] == 1.0`: use `builder.Add(r0, r1, edge)`.
  - Otherwise populate `Array1_gp_Pnt2d(1, len(stations))` mapping normalized `u_norm` onto the edge's `[first_param, last_param]` from `BRep_Tool.Range_s(edge)` (or normalized contour parameter as required by OCCT's `UandR`) and call `builder.Add(u_and_r, edge)`! Verify exact parameter domain behavior in unit tests.
- **Fillet / Chamfer failure diagnostics**:
  - Helper `_diagnose_fillet_failure(kernel, builder, base_shape, op_name) -> KernelError`:
    - Collects faulty contour indices `1..builder.NbFaultyContours()`, maps each faulty contour's edges `builder.Edge(ic, ie)` back to registered `EdgeId`s, reads `builder.StripeStatus(ic).name` (`ChFiDS_ErrorStatus`), and raises `KernelError("FILLET_FAILED", op_name, f"... statuses={statuses}", entity_ids=faulty_edge_ids)`.
- **Deterministic asymmetric & DA chamfer**:
  - When `ref_face is not None`: look up `TopoDS_Face`, verify every selected edge lies on `ref_face` (raise `KernelError("INVALID_INPUT", ...)` if not!), and call `builder.Add(d1, d2, edge, face)` or `builder.AddDA(distance, angle_rad, edge, face)`.
  - Validate `0 < angle_rad < math.pi / 2` for `chamfer_angle`.
- **`offset_3d`**:
  - Map `join` to `GeomAbs_Arc` / `GeomAbs_Intersection`.
  - Use `BRepOffsetAPI_MakeOffsetShape` with `PerformByJoin(base, distance, tolerance, BRepOffset_Skin, False, False, join_enum)`. Validate closed manifold solid & positive volume.
- **`thicken`**:
  - Accepts either a `FaceId` (planar or NURBS face) or a `ShapeId` (face/shell/open surface from T022).
  - For one-sided thickening: `BRepOffset_MakeOffset()` -> `.Initialize(shape, thickness, tolerance, BRepOffset_Skin, False, False, join_enum, True)` -> `.MakeOffsetShape()`.
  - For `symmetric=True`: thicken `+thickness / 2` and `-thickness / 2` and fuse with `BRepAlgoAPI_Fuse` (or offset surface by `-thickness / 2` then thicken by `+thickness` for cleaner single-solid topology!).
  - Validate closed solid with positive volume; raise `KernelError("SHELL_FAILED", "thicken", ...)` on failure.

### 3. `cad/dsl/part.py`
```python
def fillet(self, edges: Selection, radius: float, *, fillet_shape: FilletShape = "rational") -> Part: ...
def fillet_variable(
    self,
    edges: Selection,
    r_start: float | Sequence[tuple[float, float]],
    r_end: float | None = None,
    *,
    fillet_shape: FilletShape = "rational",
) -> Part: ...
def chamfer(
    self,
    edges: Selection,
    d1: float,
    d2: float | None = None,
    *,
    ref_face: int | EntityDescriptor | None = None,
) -> Part: ...
def chamfer_angle(
    self,
    edges: Selection,
    distance: float,
    angle_deg: float,
    ref_face: int | EntityDescriptor,
) -> Part: ...
def shell(
    self,
    open_faces: Selection,
    thickness: float,
    *,
    join: OffsetJoin = "arc",
    tolerance: float = 1e-5,
) -> Part: ...
def offset_3d(
    self,
    distance: float,
    *,
    join: OffsetJoin = "arc",
    tolerance: float = 1e-5,
) -> Part: ...
def thicken(
    self,
    thickness: float,
    *,
    symmetric: bool = False,
    join: OffsetJoin = "arc",
    tolerance: float = 1e-4,
) -> Part: ...
```
- Also add `draft_angle_deg: float = 0.0` to `Part.extrude()` and `Sketch.extrude()`.

## Verification & Tests (`tests/test_advanced_fillets_offset.py`)

- **Variable-radius fillet**:
  - Linear variable fillet (`r_start=1.0, r_end=4.0`) along a 20 mm box edge produces a valid closed solid whose volume is strictly between constant `r=1.0` and constant `r=4.0` fillets (and matches analytical integral $\int_0^L (1 - \pi/4) r(t)^2 dt$ within `< 1%`).
  - 3-station variable fillet `[(0.0, 1.0), (0.5, 3.0), (1.0, 1.0)]` produces a valid closed solid with bulging midpoint blend.
- **Fillet diagnostics**:
  - Requesting an impossible fillet (`radius=50.0` on a `10×10×10` box edge) raises `KernelError` with `code == "FILLET_FAILED"`, non-empty `entity_ids` containing the exact failing `EdgeId`, and non-empty diagnostic message.
- **Asymmetric & Distance-Angle chamfer**:
  - `chamfer(edge, d1=2.0, d2=5.0, ref_face=top_face)` removes exact prism volume `0.5 * 2 * 5 * length` AND places the `2.0 mm` setback specifically on `top_face` (verify via bounding box / adjacent face area!). Swapping `ref_face` to the side face flips the setbacks deterministically.
  - `chamfer_angle(edge, distance=2.0, angle_deg=30.0, ref_face=top_face)` removes exact volume `0.5 * 2.0 * (2.0 * tan(30°)) * length` within `< 1e-3`.
- **3D Offset & Thicken**:
  - `Part.box(10, 10, 10).offset_3d(2.0, join="intersection")` produces a `14×14×14` box (`volume == 2744.0` within `< 1e-2`).
  - `Part.box(10, 10, 10).offset_3d(-1.0, join="intersection")` produces an `8×8×8` box (`volume == 512.0` within `< 1e-2`).
  - `kernel.thicken(planar_face_10x20, 3.0)` produces a valid solid with volume `600.0` (and `symmetric=True` centers it at `z=0` with volume `600.0`).
- **Shell `join="intersection"` & Drafted Extrude**:
  - Shelled box with `join="intersection"` vs `join="arc"` both validate as closed manifold solids.
  - `Sketch().rect(20, 20).extrude(10, draft_angle_deg=5.0)` produces a valid frustum solid matching exact frustum volume!
- **Manifold Fallback**:
  - `ManifoldKernel` raises `KernelError("UNSUPPORTED_OP", ...)` cleanly for `fillet_variable`, `chamfer_angle`, `offset_3d`, and `thicken`.

## Acceptance Criteria

```bash
uv run pytest tests/test_advanced_fillets_offset.py tests/test_kernel_occt.py tests/test_kernel_manifold.py tests/test_dsl.py -v
uv run ruff check cad/kernel/_occt_features.py cad/kernel/protocol.py cad/kernel/occt.py cad/kernel/manifold.py cad/kernel/adapters.py cad/dsl/part.py tests/test_advanced_fillets_offset.py
```

## Out of Scope

- Do NOT implement freeform NURBS surface constructors (`T022`) or topological adjacency queries (`T024`).
