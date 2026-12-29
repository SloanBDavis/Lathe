# OCCT Kernel Coverage & Roadmap (`cadquery-ocp` / OCP 8.0.1.2)

**Status:** Baseline audited against `cad/kernel/protocol.py`, `cad/kernel/occt.py`, `cad/kernel/manifold.py`, `cad/kernel/adapters.py`, `cad/dsl/*`, `cad/runtime/*`, `cad/cli.py`, and planned tickets `T015`–`T019`.
**Installed OCCT Binding:** `cadquery-ocp` (`OCP.__version__ == "8.0.1.2"`, 324 submodules verified in `/workspace/cad-agent/.venv`).

## Architectural Principles (Max Out OCCT Without Leaking OCCT)

Per [ARCHITECTURE.md](ARCHITECTURE.md), Lathe maximizes Open CASCADE's full industrial B-Rep capabilities **behind** the kernel-agnostic `Kernel` protocol:

1. **Zero kernel leaks into user scripts or `cad/dsl/`**: Scripts import only `cad.dsl`. All native handles remain opaque (`ShapeId`, `FaceId`, `EdgeId`, `WireId`), coordinates remain **mm / Z-up / radians** at the kernel boundary (degrees in `cad/dsl/`), and native errors normalize to `KernelError`.
2. **Modular OCCT internals**: New OCCT implementations live in dedicated domain modules under `cad/kernel/_occt_*.py` (`_occt_curves.py`, `_occt_features.py`, `_occt_surfaces.py`, `_occt_bop.py`, `_occt_queries.py`, `_occt_hlr.py`, `_occt_interop.py`), keeping `cad/kernel/occt.py` lean (~1,100–1,300 LOC facade) and enabling parallel worker development.
3. **Graceful fallback on non-OCCT backends**: Every new `Kernel` protocol method has a full implementation in `OcctKernel`, a typed delegation stub in `cad/kernel/adapters.py` (`_NativeAdapter`), and either a native implementation or an explicit `KernelError("UNSUPPORTED_OP", op, ...)` in `ManifoldKernel`. New `KernelCapabilities` flags default to `False` so existing conformance tests and alternative kernels never silently break.
4. **Verified OCP 8.0.1.2 APIs**: Every OCCT class listed below was verified via direct Python import in `/workspace/cad-agent/.venv`. Notable OCP 8.0 specifics:
   - OCCT 8.0 replaces legacy `TColgp_*`/`TopTools_*` with `OCP.collections` (`Array1_gp_Pnt`, `Array1_gp_Pnt2d`, `Array2_gp_Pnt`, `Array1_double`, `Array2_double`, `Array1_int`, `HArray1_gp_Pnt`, `List_TopoDS_Shape`, `IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher`).
   - `OCP.RWObj` is **not bound** in `OCP 8.0.1.2` (OBJ export uses `trimesh` over `Tessellation`).
   - `OCP.GCE2d` is an empty stub module in `OCP 8.0.1.2` (2D analytic curves use `OCP.Geom2d` directly, e.g., `Geom2d_Line`, `Geom2d_Circle`, `Geom2d_Ellipse`, `Geom2d_BSplineCurve`, `Geom2d_BezierCurve`, `Geom2d_TrimmedCurve`).

---

## Executive Coverage Summary

| Domain | Supported | Partial | Missing | Planned (T015–T019) | New Tickets (T020–T026) | Deliberate Skip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Primitives & 2D/3D Curves | 8 | 1 | 9 | T018 | **T020** | — |
| 2. Sketching, Sweep, Loft & Planar Ops | 2 | 2 | 2 | T018 | **T020** | 2D constraint solver |
| 3. Fillets & Chamfers | 1 | 3 | 2 | — | **T021**, **T024** | — |
| 4. Dress-Up & Thin-Wall Features | 0 | 2 | 4 | T018 | **T021** | `MakeEvolved` |
| 5. NURBS / Freeform Surfaces & Solidify | 0 | 0 | 7 | — | **T022**, **T021** | — |
| 6. Booleans, Splitter, Section & Imprint | 3 | 0 | 4 | — | **T023** | `CellsBuilder` |
| 7. Shape Healing & Repair | 0 | 0 | 4 | — | **T023**, **T022** | — |
| 8. Projection & Cylindrical Wrap/Emboss | 0 | 0 | 3 | — | **T023** | — |
| 9. Helices & Modeled Threads | 0 | 0 | 3 | — | **T020** | — |
| 10. Defeaturing (FEA / Simplification) | 0 | 0 | 1 | — | **T023** | — |
| 11. Mass, Inertia & Geometric Queries | 7 | 1 | 6 | T015, T017 | **T024** | — |
| 12. 2D HLR & Technical Drawings (SVG/DXF) | 0 | 0 | 4 | — | **T025** | Interactive 2D sheets |
| 13. Import / Export & Interoperability | 2 | 2 | 7 | T017, T019 | **T025**, **T026** | `RWObj`, `VrmlAPI`, full GD&T UI |
| 14. Meshing Controls | 0 | 1 | 2 | — | **T026** | — |
| 15. Assembly Kinematics & Joints | 0 | 0 | 1 | T016 | — | Numerical IK |

---

## Comprehensive OCCT Capability Matrix

### 1. Primitives & 2D/3D Curves

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Box primitive | `BRepPrimAPI_MakeBox` | `supported` | — | — | `make_box`, `Part.box` (including `centered`). |
| Cylinder primitive | `BRepPrimAPI_MakeCylinder` | `supported` | — | — | `make_cylinder`, `Part.cylinder` (including `centered_z`). |
| Cone / Frustum primitive | `BRepPrimAPI_MakeCone` | `supported` | — | — | `make_cone`, `Part.cone`. |
| Sphere primitive | `BRepPrimAPI_MakeSphere` | `supported` | — | — | `make_sphere`, `Part.sphere`. |
| Torus primitive (full & partial arc) | `BRepPrimAPI_MakeTorus` | `missing` | — | **T020** | O-rings, toroidal tanks, curved elbows, seals (`make_torus`, `Part.torus`). |
| Wedge / Frustum-box primitive | `BRepPrimAPI_MakeWedge` | `missing` | — | **T020** | Tapered blocks, gussets, keys (`make_wedge`, `Part.wedge`). |
| 2D Line, 3-pt Arc, Circle | `BRepBuilderAPI_MakeEdge`, `GC_MakeArcOfCircle`, `gp_Circ` | `supported` | — | — | `Line2D`, `Arc2D`, `Circle2D` in `make_wire`. |
| 2D BSpline / NURBS curve | `GeomAPI_PointsToBSpline`, `GeomAPI_Interpolate`, `Geom_BSplineCurve` | `partial` | — | **T020** | Currently point-fit `Spline2D` only; lacks start/end tangents, explicit poles/weights/knots, and `Bezier2D`. |
| 2D Ellipse & Elliptical Arc | `GC_MakeEllipse`, `GC_MakeArcOfEllipse`, `gp_Elips` | `missing` | — | **T020** | Add `Ellipse2D` (full & angular-range arc) + `Sketch.ellipse()`. |
| 2D Bezier curve | `Geom_BezierCurve` | `missing` | — | **T020** | Add `Bezier2D` (control points + optional rational weights) + `Sketch.bezier()`. |
| 2D Sketch helpers (polygon, rounded rect, mirror, 2D offset, holes) | Pure 2D geometry (`Sketch`) + `BRepOffsetAPI_MakeOffset` | `missing` | **T018** | — | Covered by T018 (`regular_polygon`, `rounded_rect`, `polygon_hole`, `slot_hole`, `mirror`, `offset`). |
| 3D Line, Arc, Circle, Ellipse | `BRepBuilderAPI_MakeEdge`, `GC_MakeArcOfCircle`, `GC_MakeCircle`, `GC_MakeEllipse`, `GC_MakeArcOfEllipse` | `missing` | — | **T020** | Non-planar 3D space curves (`Line3D`, `Arc3D`, `Circle3D`, `Ellipse3D`). |
| 3D BSpline & Bezier curves | `GeomAPI_PointsToBSpline`, `GeomAPI_Interpolate`, `Geom_BSplineCurve`, `Geom_BezierCurve` | `missing` | — | **T020** | 3D routing paths, harnesses, ducts, guide rails (`Spline3D`, `Bezier3D`). |
| 3D Helix & Conical Spiral | `Geom_CylindricalSurface`, `Geom_ConicalSurface`, `Geom2d_Line`, `Geom2d_TrimmedCurve`, `BRepBuilderAPI_MakeEdge`, `BRepLib.BuildCurves3d_s` | `missing` | — | **T020** | Exact analytic 3D helical/spiral edge (`Helix3D` / `make_helix`). Smoke-tested in OCP 8.0.1.2. |
| 3D Wires (multi-segment space paths) | `BRepBuilderAPI_MakeWire`, `BRepBuilderAPI_MakePolygon` | `missing` | — | **T020** | `make_wire_3d(curves)` + DSL `Wire3D` builder for 3D sweeps, rails, and boundary fills. |

### 2. Sketching & Planar Operations

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Planar Extrude (one-way & symmetric) | `BRepPrimAPI_MakePrism` | `supported` | — | — | `extrude`, `Part.extrude`, `Sketch.extrude` (winding normalized in F013). |
| Tapered / Drafted Extrude | `BRepFeat_MakeDPrism` / `BRepOffsetAPI_DraftAngle` | `missing` | — | **T021** | Exposed via `extrude(..., draft_angle_rad=...)` or composed `draft()` with diagnostics. |
| Revolve (full & partial angle) | `BRepPrimAPI_MakeRevol` | `supported` | — | — | `revolve`, `Part.revolve`, `Sketch.revolve`. |
| Loft (basic ruled & smooth) | `BRepOffsetAPI_ThruSections` | `partial` | — | **T020** | Currently wires/faces only (`ruled=False`). Missing: continuity (`C0`/`G1`/`C1`/`G2`/`C2`), smoothing, compatibility alignment, start/end apex vertices (`AddVertex`), and guide-curve lofting (`capabilities().loft_with_guides` is currently `False`). |
| Sweep / Pipe along 2D or 3D path | `BRepOffsetAPI_MakePipe`, `BRepOffsetAPI_MakePipeShell`, `Law_Linear`, `Law_Interpol`, `BRepFill_TypeOfContact` | `partial` | — | **T020** | Currently uses basic `BRepOffsetAPI_MakePipe` (single profile, Frenet-only, 2D planar wire only). Upgrade to `BRepOffsetAPI_MakePipeShell`: multi-section sweep, `corrected_frenet` / `frenet` / `fixed` / `fixed_binormal` / `auxiliary_spine`, twist & scale laws, corner transitions (`transformed`/`round`/`right`). |
| 2D Geometric Constraint Solver | `Geom2dGcc` | `missing` | — | **Deliberate Skip** | Per `ARCHITECTURE.md` §7, parametric Python expressions replace interactive 2D constraint solvers. Revisit only if evals show under-constrained sketches need one. |

### 3. Fillets & Chamfers

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Constant-radius fillet | `BRepFilletAPI_MakeFillet` | `supported` | — | **T021** | Core works; T021 adds `fillet_shape` (`rational`/`quasi_angular`/`polynomial`), continuity, and fault diagnostics. |
| Variable-radius fillet (linear & multi-station/law) | `BRepFilletAPI_MakeFillet.Add(r1, r2, E)`, `Add(Array1_gp_Pnt2d, E)`, `Add(Law_Function, E)` | `missing` | — | **T021** | **Bug noted:** `OcctKernel.capabilities()` currently reports `variable_fillet=True` despite no variable-fillet API existing! T021 implements `fillet_variable()`. |
| Tangent edge-chain propagation | `BRepFilletAPI_MakeFillet` (auto-chains contours) + `TopExp.MapShapesAndAncestors_s` | `partial` | — | **T021**, **T024** | OCCT implicitly propagates tangent edges inside `MakeFillet`; T024 exposes explicit `tangent_edges()` query & `EdgeSelector.tangent_chain()` so agents can inspect/select full tangent chains deterministically. |
| Symmetric & Asymmetric chamfer (`d1`, `d2`) | `BRepFilletAPI_MakeChamfer.Add(d1, d2, E, F)` | `partial` | — | **T021** | Currently picks an arbitrary first adjacent face when `d2 is not None` (non-deterministic!). T021 adds explicit `ref_face: FaceId | None = None`. |
| Distance-Angle chamfer | `BRepFilletAPI_MakeChamfer.AddDA(dis, angle, E, F)` | `missing` | — | **T021** | Essential for machined lead-in chamfers (e.g., 1.5 mm × 30°); exposed via `chamfer_angle()` / `Part.chamfer_angle()`. |
| Robust partial failure diagnostics | `NbFaultyContours()`, `FaultyContour()`, `StripeStatus()`, `NbFaultyVertices()`, `FaultyVertex()`, `ChFiDS_ErrorStatus` | `missing` | — | **T021** | Returns exact failing `EdgeId`s in `KernelError.entity_ids` and human-readable `ChFiDS_ErrorStatus` (e.g. `WalkingFailure`, `TwistedSurface`) so the agent loop can diagnose & reduce radius on the exact offending edge! |
| 2D planar vertex fillet | `BRepFilletAPI_MakeFillet2d`, `ChFi2d` | `missing` | **T018** | **Deliberate Skip** | `Sketch.rounded_rect()` (T018) + 3D `fillet()` on extruded edges covers 99% of needs; defer 2D face-vertex `MakeFillet2d`. |

### 4. Dress-Up & Thin-Wall Features

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Draft angle / tapered faces | `BRepOffsetAPI_DraftAngle` | `partial` | — | **T021** | Basic `draft()` works; T021 adds `ProblematicShape()` entity-ID diagnostics and optional parting-plane split draft support. |
| Shell / Hollow solid | `BRepOffsetAPI_MakeThickSolid`, `BRepOffsetAPI_MakeOffsetShape` | `partial` | — | **T021** | Basic `shell()` works; T021 adds `join: Literal["arc", "intersection"]` and `tolerance` controls for crisp mitered vs rounded corners. |
| Thicken surface / shell to solid | `BRepOffset_MakeOffset(..., Thickening=True)`, `BRepOffset_Skin` | `missing` | — | **T021** | Turns open planar or freeform NURBS faces/shells into valid closed manifold solids (single-sided or symmetric). Smoke-tested in OCP 8.0.1.2! |
| 3D Solid Offset (uniform shrink / expand) | `BRepOffsetAPI_MakeOffsetShape` | `missing` | — | **T021** | Clearance skins, mold allowances, tolerance offsets (`offset_3d()`, `Part.offset_3d()`). |
| Ribs / Webs & Grid Patterns | `Part.rib()`, `Part.pattern_grid()` (or `BRepFeat_MakeLinearForm`) | `missing` | **T018** | — | Covered by T018 (`Part.rib`, `Part.pattern_grid`). |
| Standard Holes (through, blind, counterbore, countersink, ISO metric clearance & tapped) | `cad/dsl/features.py` (composed over `Part.cylinder`/`Part.cone`) | `missing` | **T018** | — | Covered by T018 (`ISO_METRIC_FASTENERS`, `Part.hole`, `counterbore_hole`, `countersink_hole`, `metric_clearance_hole`, `metric_tapped_hole`). |
| Evolved molding profile | `BRepOffsetAPI_MakeEvolved`, `BRepFill_Evolved` | `missing` | — | **Deliberate Skip** | Architectural/molding niche; superseded by `BRepOffsetAPI_MakePipeShell` (T020) + `draft()` (T021). |

### 5. NURBS / Freeform Surfaces & Surface-to-Solid

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| BSpline / NURBS surface (poles, weights, interpolation) | `Geom_BSplineSurface`, `GeomAPI_PointsToBSplineSurface`, `BRepBuilderAPI_MakeFace`, `OCP.collections.Array2_gp_Pnt` / `Array2_double` | `missing` | — | **T022** | Explicit control-net NURBS surface & 2D grid point interpolation (`make_bspline_surface`, `interpolate_surface`). |
| Bezier surface | `Geom_BezierSurface`, `BRepBuilderAPI_MakeFace` | `missing` | — | **T022** | Rational / non-rational Bezier patch (`make_bezier_surface`). |
| Coons / Gordon boundary-curve patch | `GeomFill_BSplineCurves`, `GeomFill_StretchStyle`, `GeomFill_CoonsStyle`, `GeomFill_CurvedStyle` | `missing` | — | **T022** | 2-, 3-, or 4-sided analytic Coons/Stretch/Curved surface patch (`make_coons_surface`). |
| N-sided constrained Plate / Filling surface | `BRepOffsetAPI_MakeFilling`, `GeomAbs_C0`, `GeomAbs_G1`, `GeomAbs_G2` | `missing` | — | **T022** | N-sided boundary patch with G0/G1/G2 tangency to adjacent faces and interior point constraints (`make_filling_surface`). Smoke-tested in OCP 8.0.1.2! |
| Planar, Ruled, Extruded & Revolved open surfaces | `BRepBuilderAPI_MakeFace`, `BRepFill.Face_s`/`Shell_s`, `BRepPrimAPI_MakePrism`, `BRepPrimAPI_MakeRevol` | `missing` | — | **T022** | Build open surface sheets from 2D/3D wires prior to sewing or thickening. |
| Sewing open surfaces into shell / closed solid | `BRepBuilderAPI_Sewing`, `BRepBuilderAPI_MakeSolid`, `ShapeFix_Solid` | `missing` | — | **T022** | Stitches open faces/shells within tolerance into a closed manifold solid with automatic outward orientation repair (`sew_shapes`). |
| Thicken open surface/shell to solid | `BRepOffset_MakeOffset(..., Thickening=True)` | `missing` | — | **T021** | Directly pairs with T022 (`Surface.thicken()` / `Part.thicken()`). |

### 6. Boolean Operations

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Fuse / Cut / Common (Union, Cut, Intersect) | `BRepAlgoAPI_Fuse`, `BRepAlgoAPI_Cut`, `BRepAlgoAPI_Common` | `supported` | — | — | `boolean()`, `Part.union`/`cut`/`intersect`. |
| Fuzzy Booleans, Gluing Mode, Parallelism & Same-Domain Simplification | `SetFuzzyValue()`, `SetGlue(BOPAlgo_Glue*)`, `SetRunParallel(True)`, `SimplifyResult()` | `missing` | — | **T023** | Fixes near-coplanar / tangent boolean failures common in real mechanical models! |
| General Fuse / Splitter (partition solid or face by tools/planes) | `BRepAlgoAPI_Splitter`, `BOPAlgo_Splitter` | `missing` | — | **T023** | Splits solids into sub-bodies along planes/surfaces or partitions faces for localized loads/colors/drafts (`split()`, `Part.split()`). |
| Exact B-Rep Sectioning / Slicing | `BRepAlgoAPI_Section` | `missing` | — | **T023** | Computes exact intersection wires/curves between a shape and a plane or another shape (`section()`, `Part.section()`). |
| Face Imprint (split face with projected wire) | `BRepFeat_SplitShape`, `BRepAlgoAPI_Splitter` | `missing` | — | **T023** | Imprints a closed/open wire onto solid faces (e.g., for pads, decals, FEA load regions, or parting lines). |
| Cellular / Multi-Domain Volume Builder | `BOPAlgo_CellsBuilder`, `BOPAlgo_MakerVolume` | `missing` | — | **Deliberate Skip** | Specialized FEA multi-domain cellular topology; `BRepAlgoAPI_Splitter` (T023) covers standard mechanical splitting. |

### 7. Shape Healing & Repair

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| General Shape & Solid Healing | `ShapeFix_Shape`, `ShapeFix_Solid`, `ShapeFix_Shell`, `ShapeFix_Face`, `ShapeFix_Wire` | `missing` | — | **T023** | Repairs imported STEP/IGES solids, bad orientations, missing pcurves, and broken wires (`heal()`, `Part.heal()`). |
| Same-Domain Face/Edge Unification | `ShapeUpgrade_UnifySameDomain` | `missing` | — | **T023** | Merges coplanar/co-cylindrical split faces and collinear edges after booleans — dramatically improves subsequent filleting & face selection! |
| Fix Small Edges / Sliver Faces / Small Solids | `ShapeFix_FixSmallFace`, `ShapeFix_FixSmallSolid`, `ShapeFix_ShapeTolerance`, `ShapeAnalysis_FreeBounds` | `missing` | — | **T023** | Cleans degenerate sliver faces & micro-edges that break fillets, shells, and STEP imports. |
| Surface Sewing | `BRepBuilderAPI_Sewing` | `missing` | — | **T022**, **T023** | Exposed standalone in T022 (`sew_shapes`) and optionally invoked inside `heal(sew=True)` in T023. |

### 8. Projection & Wrap

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Directional & Normal Projection of Wires onto Faces/Solids | `BRepProj_Projection`, `BRepOffsetAPI_NormalProjection` | `missing` | — | **T023** | Projects 2D/3D wires onto arbitrary curved surfaces (along a direction vector or surface normal) (`project_wire()`). |
| Imprint / Split Face with Projected Wire | `BRepFeat_SplitShape`, `BRepAlgoAPI_Splitter` | `missing` | — | **T023** | Combines projection + face splitting (`imprint()`). |
| Cylindrical Wrap & Emboss / Deboss | `Geom_CylindricalSurface`, `Geom2d_*`, `BRepLib.BuildCurves3d_s`, `BRepOffset_MakeOffset`, `BRepAlgoAPI_Fuse`/`Cut` | `missing` | — | **T023** | Maps a 2D sketch `(x, y)` onto `(theta = x/R, z = y)` on a cylinder to create exact curved slots, cam tracks, knurling patterns, and embossed/debossed pads (`wrap_cylinder()`, `Part.emboss()`). |

### 9. Helices & Threads

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 3D Helical Wire (cylindrical & conical/tapered, LH/RH) | `Geom_CylindricalSurface`, `Geom_ConicalSurface`, `Geom2d_Line`, `Geom2d_TrimmedCurve`, `BRepLib.BuildCurves3d_s` | `missing` | — | **T020** | Exact analytic 3D helical wire (`Helix3D`, `Wire3D.helix()`). |
| Swept Thread Profile along Helix | `BRepOffsetAPI_MakePipeShell` with `SetMode(gp_Dir)` / `auxiliary_spine` + `MakeSolid()` | `missing` | — | **T020** | Fixed-binormal / Frenet-free sweep prevents profile twist along steep helices! |
| Modeled & Cosmetic ISO Metric Threads | `cad/dsl/curves3d.py` / `ISO_METRIC_FASTENERS` + `Part.thread()` | `missing` | — | **T020** | Opt-in real 3D ISO 68-1 60° external/internal threads (with lead-in chamfer & radial clearance for 3D printing/machining) plus lightweight cosmetic thread metadata option. |

### 10. Defeaturing

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Direct Face Removal / Defeaturing (remove fillets, holes, bosses) | `BRepAlgoAPI_Defeaturing` | `missing` | — | **T023** | Removes selected faces and cleanly extends/re-intersects neighboring faces. Smoke-tested in OCP 8.0.1.2 (restored exact 6000.00 mm³ box after removing through-hole)! Critical for FEA prep & editing imported STEP models. |

### 11. Mass, Inertia & Geometric Queries

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Volume, Surface Area, Center of Mass, Inertia Tensor | `BRepGProp`, `GProp_GProps` | `supported` | — | — | `mass_properties()`, `Part.mass_properties()`. |
| Assembly Parallel-Axis Mass Properties & BOM | `cad/dsl/materials.py` | `missing` | **T017** | — | Covered by T017 (`Material`, `Assembly.mass_properties()`, `Assembly.bom()`). |
| Bounding Box (exact optimal) | `BRepBndLib.AddOptimal_s`, `Bnd_Box` | `supported` | — | — | `bounding_box()`, `Part.bbox()`. |
| Exact Minimum Distance & Closest Points | `BRepExtrema_DistShapeShape` | `supported` | — | — | `min_distance()`, `Part.min_distance()`. |
| Pairwise Interference & Minimum Clearance | `BRepExtrema_DistShapeShape`, `BRepAlgoAPI_Common` | `partial` | **T015** | — | Kernel `interference(clearance_tol=...)` supported; assembly-wide `expect_min_clearance()` with pair/prefix exclusions in T015. |
| Principal Moments & Principal Axes of Inertia | `GProp_GProps.PrincipalProperties()`, `GProp_PrincipalProps` | `missing` | — | **T024** | Principal inertia moments, orthonormal principal axes, and radii of gyration (`principal_inertia()`). |
| Point-in-Solid Classification (single & batch) | `BRepClass3d_SolidClassifier`, `TopAbs_IN`/`OUT`/`ON` | `missing` | — | **T024** | Exact B-Rep containment test for collision probes, sensors, mounting points (`classify_point()`, `Part.contains_point()`). |
| Closest Point on Shape / Face Projection | `BRepExtrema_DistShapeShape`, `GeomAPI_ProjectPointOnSurf`, `GeomAPI_ProjectPointOnCurve` | `missing` | — | **T024** | Projects arbitrary 3D points onto faces/edges/solids returning distance, foot point, and `(u, v)` parameters. |
| Surface Normal, Tangents & Curvature at UV (and Curve Tangent/Curvature) | `BRepAdaptor_Surface`, `BRepLProp_SLProps`, `BRepLProp_CLProps` | `missing` | — | **T024** | Exact Gaussian, mean, min/max principal curvatures, normal, and principal directions at normalized `(u, v)` (`eval_face()`, `eval_edge()`). |
| Face / Edge / Vertex Adjacency & Tangent Edge Chains | `TopExp.MapShapesAndAncestors_s`, `BRepLProp_CLProps` | `missing` | — | **T024** | Topological graph queries (`adjacent_faces`, `face_edges`, `edge_faces`, `tangent_edges`) + DSL selectors (`FaceSelector.adjacent_to()`, `EdgeSelector.of_face()`, `EdgeSelector.shared_by()`, `EdgeSelector.tangent_chain()`). |
| Self-Intersection & B-Rep Validity Diagnostics | `BRepCheck_Analyzer`, `BOPAlgo_ArgumentAnalyzer`, `BRepExtrema_ShapeProximity` | `supported` | — | **T024** | Basic `validate()` supported (hardened in F013); T024 adds detailed faulty-entity diagnostics / proximity query if needed. |

### 12. 2D Hidden Line Removal (HLR) & Technical Drawings

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Exact Analytic 2D HLR Projection (visible, hidden, outline, smooth edges) | `HLRBRep_Algo`, `HLRAlgo_Projector`, `HLRBRep_HLRToShape` (`VCompound`, `HCompound`, `OutLineVCompound`, `OutLineHCompound`, `Rg1LineVCompound`) | `missing` | — | **T025** | Smoke-tested in OCP 8.0.1.2 (box -> 9 visible, 3 hidden edges). Returns exact 2D line/arc/polyline primitives! |
| Sectioned Orthographic Drawing Views | `BRepAlgoAPI_Section` + `BRepAlgoAPI_Cut` half-space + `HLRBRep_Algo` | `missing` | — | **T025** | Generates crisp cut-plane section outlines alongside visible/hidden background lines. |
| 2D Vector SVG Technical Drawing Export (single & 3-view + iso sheet) | Pure-Python SVG writer over HLR 2D primitives | `missing` | — | **T025** | Zero extra dependencies; 1:1 mm scale, distinct solid/dashed strokes, bounding dimensions & title block (`export_svg`, `cad export-drawing`). |
| 2D Vector DXF Export (and 2D DXF Sketch Import) | Pure-Python ASCII DXF R12/R2000 writer/reader (`LINE`, `ARC`, `CIRCLE`, `LWPOLYLINE`) | `missing` | — | **T025** | Directly ready for laser cutting, waterjet, CNC, and KiCad board outlines (`export_dxf`, `Sketch.from_dxf`, `cad export-drawing`). |
| Interactive Desktop 2D Drafting Sheet UI | — | `missing` | — | **Deliberate Skip** | Per `ARCHITECTURE.md` §1, no interactive 2D drafting UI; programmatic SVG/DXF generation via T025 serves manufacturing & documentation cleanly. |

### 13. Import / Export & Interoperability

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| STEP Export / Import (flat bodies) | `STEPCAFControl_Writer`/`Reader`, `STEPControl_Reader` | `supported` | — | — | Working in `OcctKernel.export_step` / `import_step`. |
| XCAF STEP Assembly Hierarchy, Prototype Instancing & Colors | `XCAFDoc_ShapeTool`, `XCAFDoc_ColorTool`, `Quantity_Color` (`Quantity_TOC_sRGB`) | `partial` | **T019**, **T017** | — | Covered by T019 (kernel) & T017 (Assembly/CLI wiring). |
| XCAF STEP AP242 Schema Selection, Materials & Metadata Roundtrip | `Interface_Static`, `XCAFDoc_MaterialTool`, `STEPCAFControl_Writer.SetMaterialMode`, `XCAFDoc_DimTolTool` | `missing` | — | **T026** | Select AP242DIS vs AP214CD, export material name & density into XCAF STEP, and read back colors & materials on `import_step_metadata()`. |
| Full ASME Y14.5 Semantic GD&T / PMI Authoring | `XCAFDoc_DimTolTool`, `XCAFDimTolObjects` | `missing` | — | **Deliberate Skip** | High schema complexity with low near-term agent ROI; defer until manufacturing-tolerance evals demand semantic GD&T frames. |
| IGES Import / Export | `IGESCAFControl_Reader`/`Writer`, `IGESControl_Reader`/`Writer` | `missing` | — | **T026** | Legacy aerospace/CAM interoperability (`import_iges`, `export_iges`). |
| Native OCCT `.brep` Import / Export | `BRepTools.Write_s`, `BRepTools.Read_s`, `BinTools` | `missing` | — | **T026** | Lossless, exact, ultra-fast B-Rep serialization for caching, fixtures, and kernel debugging (`import_brep`, `export_brep`). |
| STL Export (binary/ASCII) & Import | `StlAPI_Writer`, `StlAPI_Reader`, `BRepMesh_IncrementalMesh` | `missing` | — | **T026** | Standard 3D printing / additive manufacturing export (`export_stl`, `import_stl`). |
| glTF / GLB Export | `cad/runtime/artifacts.py:write_glb` + `RWGltf_CafWriter`, `XCAFDoc_VisMaterialTool` | `partial` | — | **T026** | `write_glb` already produces PickMap-aligned GLB for the viewer; T026 adds direct CLI `cad export model.py --output out.glb/.gltf` and native XCAF `export_gltf` with PBR materials & hierarchy. |
| OBJ Mesh Export | `trimesh` over `Tessellation` (`OCP.RWObj` absent in OCP 8.0.1.2!) | `missing` | — | **T026** | Verified `OCP.RWObj` is not built in `cadquery-ocp 8.0.1.2`; cleanly exported via installed `trimesh` with exact per-body groups & normals. |
| VRML Export | `VrmlAPI` | `missing` | — | **Deliberate Skip** | Obsolete format superseded by glTF/GLB. |

### 14. Meshing Controls

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Global Linear & Angular Deflection | `BRepMesh_IncrementalMesh(shape, lin, False, ang)` | `partial` | — | **T026** | Currently hardcodes `isRelative=False`, single-threaded, and ignores interior/min-size controls. |
| Full `IMeshTools_Parameters` (Relative Mode, Parallel Meshing, MinSize, Interior Deflection, Surface Deflection Control) | `IMeshTools_Parameters`, `BRepMesh_IncrementalMesh(shape, params)` | `missing` | — | **T026** | Exposes `MeshOptions` in `Kernel.tessellate()` enabling fast parallel meshing and high-quality curvature-adaptive meshes. |
| Per-Part Adaptive Mesh Quality Override | `Part.with_mesh_quality(...)` -> `_worker.py` / `export_stl` / `write_glb` | `missing` | — | **T026** | Lets fine features (threads, small gears, optical lenses) tessellate tightly while coarse housings stay fast. |

### 15. Assembly Kinematics & Joints

| Capability | Verified OCP 8.0.1.2 Class(es) | Current Status | Planned Ticket (T015–T019) | New Ticket (T020+) | Notes / Rationale |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Kinematic Joints (`fixed`, `revolute`, `prismatic`, `cylindrical`, `ball`), FK Solver, Named Poses, Motion Sweeps & Grouped Exploded Views | Kernel-agnostic (`cad/dsl/kinematics.py`, `cad/dsl/assembly.py`) | `missing` | **T016** | — | Covered by T016. |
| Numerical Inverse Kinematics (IK) & Rigid-Body Dynamics | — | `missing` | — | **Deliberate Skip** | Explicitly deferred per T016; FK + pose sweeps satisfy articulated mechanical design verification. |

### Other OCCT Subsystems Evaluated & Deliberately Skipped

| OCCT Subsystem | Rationale |
| :--- | :--- |
| `AIS`, `V3d`, `OpenGl`, `Graphic3d`, `Prs3d` | OCCT desktop OpenGL viewer stack; Lathe uses headless PyVista/rasterizer + Three.js browser viewer (`ARCHITECTURE.md` §2). |
| `BRepMAT2d` | 2D medial axis / Voronoi skeleton for CAM pocketing and font centerlines; out of scope for B-Rep solid modeling. |
| `BRepGraph` (OCCT 8.0 experimental graph) | Low-level internal topology representation; `TopExp` + `EntityDescriptor` already provide a stable cross-kernel boundary. |
| `OCP.RWObj` | Not compiled/packaged in `cadquery-ocp 8.0.1.2` (verified via import probe); replaced by `trimesh` in T026. |

---

## New Tickets (`T020`–`T026`) & Parallel Execution Wave Plan

All new tickets follow Audit Waves 0–4 (`F013`–`F015`, `T015`–`T019`) without modifying `tickets/INDEX.md` yet.

| ID | Title | Dependencies | Dedicated Non-Overlapping Modules Owned | File |
| :--- | :--- | :--- | :--- | :--- |
| **T020** | 3D Curves, Helices, Torus/Wedge Primitives, Advanced Pipe/Sweep, Guide-Curve Loft & ISO Threads | T018, T019 | `cad/kernel/_occt_curves.py`, `cad/dsl/curves3d.py`, `tests/test_curves3d_sweep_loft.py` | [T020](tickets/T020-3d-curves-helices-advanced-sweep-and-loft.md) |
| **T021** | Variable-Radius Fillets, Distance-Angle Chamfers, Fillet Diagnostics, 3D Offset & Surface Thickening | T019 | `cad/kernel/_occt_features.py`, `tests/test_advanced_fillets_offset.py` | [T021](tickets/T021-advanced-fillets-chamfers-offset-and-thicken.md) |
| **T022** | Freeform NURBS/Bezier Surfaces, Coons/Filling Patches & Surface-to-Solid Sewing | T021 | `cad/kernel/_occt_surfaces.py`, `cad/dsl/surfaces.py`, `tests/test_surfaces_and_sewing.py` | [T022](tickets/T022-nurbs-surfaces-filling-sewing-and-surface-to-solid.md) |
| **T023** | Fuzzy Booleans, General Splitter, Sectioning, Projection/Wrap/Emboss, Shape Healing & Defeaturing | T020, T021 | `cad/kernel/_occt_bop.py`, `tests/test_bop_heal_defeature.py` | [T023](tickets/T023-fuzzy-booleans-split-section-projection-healing-and-defeaturing.md) |
| **T024** | Principal Inertia, Point-in-Solid Classification, Surface/Curve Curvature & Topology Adjacency Queries | T019 | `cad/kernel/_occt_queries.py`, `tests/test_geometric_queries.py` | [T024](tickets/T024-geometric-queries-curvature-classification-and-adjacency.md) |
| **T025** | 2D Hidden Line Removal (HLR) Projections & Pure-Python SVG / DXF Technical Drawing Export | T023 | `cad/kernel/_occt_hlr.py`, `cad/dsl/drawing.py`, `tests/test_hlr_drawings.py` | [T025](tickets/T025-hlr-2d-projections-and-svg-dxf-drawing-export.md) |
| **T026** | Multi-Format Interop (IGES, BREP, STL, glTF, OBJ, AP242 Materials) & Adaptive Meshing Controls | T017, T019 | `cad/kernel/_occt_interop.py`, `tests/test_interop_and_meshing.py` | [T026](tickets/T026-multi-format-interop-xcaf-metadata-and-meshing-controls.md) |

### Execution Wave Plan (Post Audit Wave 4 / `T017`)

Because `cad/kernel/protocol.py`, `cad/kernel/occt.py`, `cad/kernel/manifold.py`, `cad/kernel/adapters.py`, and `cad/dsl/part.py` are shared facade files, **90% of each ticket's code lives in its own isolated `_occt_*.py`, `cad/dsl/*.py`, and `tests/test_*.py` module**, while the shared facades receive only thin 2–5 line delegation methods.

```text
Wave 5 (Core Geometry & Local Features — run sequentially on protocol facade OR 3-way parallel with trivial facade merge)
  [T020] 3D Curves, Helices, Torus/Wedge, PipeShell, Guide-Loft & Threads
         (owns: _occt_curves.py, curves3d.py, test_curves3d_sweep_loft.py)
  [T021] Variable Fillets, DA Chamfers, Diagnostics, 3D Offset & Thicken
         (owns: _occt_features.py, test_advanced_fillets_offset.py)
  [T024] Principal Inertia, Point-in-Solid, Curvature & Topology Adjacency
         (owns: _occt_queries.py, selectors.py additions, test_geometric_queries.py)
     │
     ├──────────────────────────────────────────────────────┐
     ▼                                                      ▼
Wave 6 (Surfaces & Advanced Booleans/Healing — 2-way parallel module ownership)
  [T022] NURBS/Bezier Surfaces, Coons/Filling & Sewing      [T023] Fuzzy Booleans, Splitter, Section,
         (owns: _occt_surfaces.py, surfaces.py,                    Projection, Cylindrical Wrap/Emboss,
          test_surfaces_and_sewing.py)                             Shape Healing & Defeaturing
                                                                   (owns: _occt_bop.py,
                                                                    test_bop_heal_defeature.py)
     │                                                      │
     └──────────────────────────┬───────────────────────────┘
                                ▼
Wave 7 (2D Drawings & Full Interop / Adaptive Meshing — 2-way parallel module ownership)
  [T025] HLR 2D Projections & SVG / DXF Drawing Export      [T026] Multi-Format Interop (IGES/BREP/STL/
         (owns: _occt_hlr.py, drawing.py,                          glTF/OBJ/AP242) & Adaptive Meshing
          test_hlr_drawings.py, cli `export-drawing`)              (owns: _occt_interop.py,
                                                                    test_interop_and_meshing.py,
                                                                    cli `export`)
```

### Merge Strategy for Parallel Workers

- **Strict zero-conflict option**: Execute each wave's tickets sequentially against `main` (each ticket is cleanly scoped at ~350–600 LOC + tests and lands in a single PR).
- **High-throughput parallel option**: Spawn sibling tickets in the same wave in parallel worktrees; because all heavy logic sits in exclusively owned `_occt_*.py` and `cad/dsl/*.py` modules, rebasing the second sibling onto the first requires resolving only additive imports/delegation lines in `protocol.py`, `occt.py`, `manifold.py`, `adapters.py`, and `part.py`.
