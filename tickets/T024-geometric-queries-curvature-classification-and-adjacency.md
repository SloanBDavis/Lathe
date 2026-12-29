# T024: Principal Inertia, Point-in-Solid Classification, Surface/Curve Curvature & Topology Adjacency Queries

**Dependencies:** T019 (OCCT Coverage Wave 5)

## Scope

Give agents and verification scripts full analytical geometric inspection over OCCT B-Rep models — closing every gap in mass/inertia, containment, local differential geometry, and topological graph navigation:

1. **Principal Inertia & Radii of Gyration (`principal_inertia`)**:
   - Compute exact principal moments of inertia `(Ix, Iy, Iz)`, right-handed orthonormal principal axes `(ax1, ax2, ax3)`, and radii of gyration `(rx, ry, rz)` via `GProp_GProps.PrincipalProperties()` (`GProp_PrincipalProps`).
2. **Exact Point-in-Solid Classification (`classify_point` / `classify_points`)**:
   - Classify single or batch 3D query points against a B-Rep solid as `"in"`, `"out"`, or `"on"` via `BRepClass3d_SolidClassifier` (`TopAbs_IN`, `TopAbs_OUT`, `TopAbs_ON`).
3. **Closest Point & Local Surface / Curve Differential Geometry (`eval_face`, `eval_edge`, `closest_point`)**:
   - `eval_face(shape, face_id, u_norm=0.5, v_norm=0.5)` via `BRepAdaptor_Surface` + `BRepLProp_SLProps`: exact 3D point, outward-oriented unit normal (accounting for `TopAbs_REVERSED`), partial derivatives `d1u`/`d1v`, Gaussian curvature, mean curvature, min/max principal curvatures, and principal curvature directions.
   - `eval_edge(shape, edge_id, t_norm=0.5)` via `BRepAdaptor_Curve` + `BRepLProp_CLProps`: exact 3D point, unit tangent (accounting for edge orientation), and curvature.
   - `closest_point(shape, point)` via `BRepExtrema_DistShapeShape` (with `BRepBuilderAPI_MakeVertex`) returning exact distance and foot point on the solid/face/edge.
4. **Topological Adjacency & Tangent Edge-Chain Queries**:
   - `adjacent_faces(shape, face_id) -> list[EntityDescriptor]`
   - `face_edges(shape, face_id) -> list[EntityDescriptor]`
   - `edge_faces(shape, edge_id) -> list[EntityDescriptor]`
   - `tangent_edges(shape, edge_id, angle_tol_rad=1e-2) -> list[EntityDescriptor]`: walks vertex-connected edges in `shape` whose tangents are G1-continuous within `angle_tol_rad`, returning the complete tangent edge chain (critical for deterministic fillet/chamfer selection!).
5. **Ergonomic DSL Selectors & Queries**:
   - `FaceSelector.adjacent_to(part, face)` / `Part.adjacent_faces(face)`
   - `EdgeSelector.of_face(part, face)` / `Part.edges_of_face(face)`
   - `EdgeSelector.shared_by(part, face_a, face_b)`
   - `Part.tangent_edges(edge, angle_tol_deg=1.0)`
   - `Part.contains_point(point, tol=1e-6)` / `Part.classify_point(point, tol=1e-6)`
   - `Part.principal_inertia()`, `Part.eval_face(face, u_norm=0.5, v_norm=0.5)`, `Part.eval_edge(edge, t_norm=0.5)`, `Part.closest_point(point)`.

## Files to Create / Modify

- `cad/kernel/_occt_queries.py` (create — owns all OCCT principal inertia, point classification, SLProps/CLProps curvature, closest point, and TopExp adjacency/tangent-chain queries)
- `cad/kernel/protocol.py` (modify — add `PrincipalInertia`, `SurfaceEval`, `CurveEval`, `PointClassification` types & new `Kernel` query methods)
- `cad/kernel/occt.py` (modify — thin delegation to `_occt_queries.py`)
- `cad/kernel/manifold.py` (modify — implement `principal_inertia` via eigen-decomposition of `mass_properties().inertia_tensor` and `classify_point` via `trimesh.contains` OR raise `KernelError("UNSUPPORTED_OP", ...)` for analytic B-Rep curvature/adjacency methods)
- `cad/kernel/adapters.py` (modify — forward new query methods)
- `cad/dsl/part.py` (modify — add high-level query methods on `Part`)
- `cad/dsl/selectors.py` (modify — attach `part` context reference optionally or add helper selectors `adjacent_to`, `of_face`, `shared_by`, `tangent_chain` cleanly)
- `cad/dsl/__init__.py` (modify — export `PrincipalInertia`, `SurfaceEval`, `CurveEval`)
- `tests/test_geometric_queries.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/kernel/protocol.py`
```python
PointClassification = Literal["in", "out", "on"]

@dataclass(frozen=True)
class PrincipalInertia:
    moments: Vec3                          # principal moments (unit density, mm^5)
    axes: tuple[Vec3, Vec3, Vec3]          # corresponding unit principal axes
    radii_of_gyration: Vec3                # mm

@dataclass(frozen=True)
class SurfaceEval:
    point: Vec3
    normal: Vec3                           # outward face unit normal
    d1u: Vec3
    d1v: Vec3
    gaussian_curvature: float | None = None
    mean_curvature: float | None = None
    min_curvature: float | None = None
    max_curvature: float | None = None
    min_curvature_dir: Vec3 | None = None
    max_curvature_dir: Vec3 | None = None

@dataclass(frozen=True)
class CurveEval:
    point: Vec3
    tangent: Vec3                          # oriented unit tangent
    curvature: float

class Kernel(Protocol):
    def principal_inertia(self, shape: ShapeId) -> PrincipalInertia: ...
    def classify_point(
        self, shape: ShapeId, point: Vec3, tol: float = 1e-6
    ) -> PointClassification: ...
    def classify_points(
        self, shape: ShapeId, points: Sequence[Vec3], tol: float = 1e-6
    ) -> list[PointClassification]: ...
    def closest_point(self, shape: ShapeId, point: Vec3) -> DistanceResult: ...
    def eval_face(
        self, shape: ShapeId, face: FaceId, u_norm: float = 0.5, v_norm: float = 0.5
    ) -> SurfaceEval: ...
    def eval_edge(
        self, shape: ShapeId, edge: EdgeId, t_norm: float = 0.5
    ) -> CurveEval: ...
    def adjacent_faces(self, shape: ShapeId, face: FaceId) -> list[EntityDescriptor]: ...
    def face_edges(self, shape: ShapeId, face: FaceId) -> list[EntityDescriptor]: ...
    def edge_faces(self, shape: ShapeId, edge: EdgeId) -> list[EntityDescriptor]: ...
    def tangent_edges(
        self, shape: ShapeId, edge: EdgeId, angle_tol_rad: float = 1e-2
    ) -> list[EntityDescriptor]: ...
```

### 2. `cad/kernel/_occt_queries.py` (Verified OCP 8.0.1.2 Implementation)
- **`principal_inertia`**:
  - `props = _props(base, "solid")` -> `pp = props.PrincipalProperties()`.
  - `m1, m2, m3 = pp.Moments()`, `r1, r2, r3 = pp.RadiusOfGyration()`, axes `pp.FirstAxisOfInertia().Coord()`, `SecondAxisOfInertia()`, `ThirdAxisOfInertia()`.
- **`classify_point` / `classify_points`**:
  - Reuse a single `BRepClass3d_SolidClassifier(base)` instance across all points in `classify_points`!
  - Call `clf.Perform(gp_Pnt(*pt), tol)` -> map `TopAbs_IN` -> `"in"`, `TopAbs_OUT` -> `"out"`, `TopAbs_ON` -> `"on"`.
- **`closest_point`**:
  - `v = BRepBuilderAPI_MakeVertex(gp_Pnt(*point)).Vertex()` -> `BRepExtrema_DistShapeShape(v, base)` -> `DistanceResult(dist, point, closest_pt)`.
- **`eval_face`**:
  - Look up `face` on `shape`, wrap with `surf = BRepAdaptor_Surface(face)`.
  - Map `u_norm, v_norm in [0, 1]` to `u = umin + u_norm * (umax - umin)`, `v = vmin + v_norm * (vmax - vmin)` (using `BRepTools.UVBounds_s(face)`).
  - Evaluate `sl = BRepLProp_SLProps(surf, u, v, 2, 1e-7)`:
    - Flip `normal` (and sign of mean/min/max curvatures) when `face.Orientation() == TopAbs_REVERSED` so normals always point outward!
    - If `sl.IsCurvatureDefined()`: populate `gaussian_curvature`, `mean_curvature`, `min_curvature`, `max_curvature`; if not `sl.IsUmbilic()`: extract `gp_Dir` pair via `sl.CurvatureDirections(dmin, dmax)`.
- **`eval_edge`**:
  - Wrap with `BRepAdaptor_Curve(edge)`, map `t_norm` to `[first, last]` (reversing `t_norm -> 1 - t_norm` and negating tangent when `edge.Orientation() == TopAbs_REVERSED`), evaluate `BRepLProp_CLProps(curve, t, 2, 1e-7)`.
- **Topology adjacency (`TopExp`)**:
  - Build `EdgeFaceMap()` (`IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher`) via `TopExp.MapShapesAndAncestors_s(base, TopAbs_EDGE, TopAbs_FACE, ef_map)` and `ve_map` (`TopAbs_VERTEX` -> `TopAbs_EDGE`).
  - `face_edges`: all non-degenerated edges of `face`.
  - `edge_faces`: all faces mapped to `edge` in `ef_map`.
  - `adjacent_faces`: union of `edge_faces(e)` for `e` in `face_edges(face)` excluding `face` itself.
  - `tangent_edges`: BFS from `seed_edge` across shared vertices (`ve_map`), computing end tangents via `BRepLProp_CLProps` at the shared vertex parameter and stepping to neighbor edge `e2` when the absolute cosine of meeting tangents is `>= cos(angle_tol_rad)` (handling seam/reversal cleanly).

### 3. `cad/dsl/selectors.py` & `cad/dsl/part.py`
- Keep `FaceSelector` and `EdgeSelector` 100% backward compatible when constructed without a parent `shape_id`, and allow `Part.faces()` / `Part.edges()` to attach `shape_id` so fluent chained selectors work seamlessly:
  - `part.faces().top().adjacent()` (or `part.adjacent_faces(face)`)
  - `part.faces().top().edges()` (returns `EdgeSelector` of all edges bounding the selected face(s)!)
  - `part.edges().of_face(top_face)` / `part.edges().shared_by(face_a, face_b)`
  - `part.edges().tangent_chain(seed_edge, angle_tol_deg=1.0)`
- Add `Part.principal_inertia()`, `Part.classify_point()`, `Part.contains_point()`, `Part.closest_point()`, `Part.eval_face()`, `Part.eval_edge()`.

## Verification & Tests (`tests/test_geometric_queries.py`)

- **Principal Inertia**:
  - Rectangular box `10×20×30` rotated by 37° about an arbitrary axis: `principal_inertia().moments` match analytical $\frac{V}{12}(b^2+c^2), \frac{V}{12}(a^2+c^2), \frac{V}{12}(a^2+b^2)$ within `< 1e-4` and `axes` are orthonormal!
- **Point-in-Solid Classification**:
  - Box `[0,10]^3` with a `r=2` center through-hole:
    - `(1, 1, 5)` -> `"in"`
    - `(5, 5, 5)` (inside the hole!) -> `"out"`
    - `(0, 5, 5)` (on boundary face) -> `"on"`
    - `(20, 0, 0)` -> `"out"`
    - Batch `classify_points` matches single calls.
- **Curvature & Normal Evaluation**:
  - Sphere of radius `R=10`: `eval_face` at `(0.5, 0.5)` returns outward unit normal, `gaussian_curvature == pytest.approx(1 / 100, rel=1e-4)`, `abs(mean_curvature) == pytest.approx(1 / 10, rel=1e-4)`.
  - Cylinder of radius `R=5`: `gaussian_curvature == pytest.approx(0.0, abs=1e-6)`, `max(|min_k|, |max_k|) == pytest.approx(1 / 5, rel=1e-4)`.
  - Circular edge of radius `R=5`: `eval_edge` returns `curvature == pytest.approx(1 / 5, rel=1e-4)`.
- **Closest Point**:
  - Point `(15, 5, 5)` to `[0,10]^3` box gives `distance == 5.0` and `point_b == (10, 5, 5)`.
- **Adjacency & Tangent Chain**:
  - Box: `top_face` has 4 `adjacent_faces` and 4 `face_edges`; any box edge has 2 `edge_faces`; `shared_by(top_face, front_face)` returns exactly 1 edge.
  - Extruded `Sketch().rounded_rect(20, 10, 2)` (4 straight + 4 tangent arc edges around top perimeter): `tangent_edges(seed_top_edge)` returns all **8** tangent perimeter edges, while a sharp box returns only **1** edge!
- **Manifold Fallback**:
  - `ManifoldKernel` either computes `principal_inertia`/`classify_point` accurately or raises `KernelError("UNSUPPORTED_OP", ...)` cleanly for B-Rep curvature/adjacency queries.

## Acceptance Criteria

```bash
uv run pytest tests/test_geometric_queries.py tests/test_kernel_occt.py tests/test_kernel_manifold.py tests/test_dsl.py -v
uv run ruff check cad/kernel/_occt_queries.py cad/kernel/protocol.py cad/kernel/occt.py cad/kernel/manifold.py cad/kernel/adapters.py cad/dsl/part.py cad/dsl/selectors.py cad/dsl/__init__.py tests/test_geometric_queries.py
```

## Out of Scope

- Do NOT modify `cad/runtime/*`, `cad/cli.py`, or `viewer/*`.
- Do NOT implement HLR projection (`T025`) or multi-format I/O (`T026`).
