# OCCT 8.0 Kernel Coverage (`cadquery-ocp` / OCP 8.0.1.2)

**Baseline Audited:** `92ce9d7` (initial capability matrix recorded in `5fbee1f`)
**Current State:** `48e2269` (all tickets `F013`–`F021` and `T015`–`T026` implemented and merged)
**Installed OCCT Binding:** `cadquery-ocp` (`OCP.__version__ == "8.0.1.2"`, 324 submodules verified)

---

## Before vs After Summary (`92ce9d7` → `48e2269`)

Exact row counts from the 90-capability OCCT 8.0 matrix below across all 15 CAD domains:

| Metric | Before (`92ce9d7`) | After (`48e2269`) | Delta | Share of All 90 | Share of 82 In-Scope |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Supported** | 14 | **82** | **+68** | 15.6% → **91.1%** | 17.1% → **100.0%** |
| **Partial** | 11 | **0** | **-11** | 12.2% → **0.0%** | 13.4% → **0.0%** |
| **Missing (In-Scope)** | 57 | **0** | **-57** | 63.3% → **0.0%** | 69.5% → **0.0%** |
| **Missing (Deliberate Skip)** | 8 | **8** | 0 | 8.9% → **8.9%** | — |
| **Total Missing (All)** | 65 | **8** | **-57** | 72.2% → **8.9%** | — |
| **Total Capabilities** | **90** | **90** | 0 | 100.0% | 82 in-scope + 8 deliberate skips |

> **Result:** **100% of in-scope OCCT 8.0 capabilities (82 / 82)** are now implemented, verified, and exposed behind Lathe's kernel-agnostic `Kernel` protocol and `cad.dsl` API. Every `OcctKernel.capabilities()` flag for B-Rep modeling is now `True` (`variable_fillet`, `draft`, `loft_with_guides`, `op_history`, `step_assembly_io`, `curves_3d`, `freeform_surfaces`, `fuzzy_booleans`, `defeaturing`, `hlr_projection`, `iges_io`, `brep_io`; only `usd_brep_native` remains `False`).

---

## Architectural Principles (Max Out OCCT Without Leaking OCCT)

Per [ARCHITECTURE.md](ARCHITECTURE.md), Lathe maximizes Open CASCADE's full industrial B-Rep capabilities **behind** the kernel-agnostic `Kernel` protocol:

1. **Zero kernel leaks into user scripts or `cad/dsl/`**: Scripts import only `cad.dsl`. All native handles remain opaque (`ShapeId`, `FaceId`, `EdgeId`, `WireId`), coordinates remain **mm / Z-up / radians** at the kernel boundary (degrees in `cad/dsl/`), and native errors normalize to `KernelError`.
2. **Modular OCCT internals**: Domain implementations live in dedicated internal modules under `cad/kernel/_occt_*.py` (`_occt_curves.py`, `_occt_features.py`, `_occt_surfaces.py`, `_occt_bop.py`, `_occt_queries.py`, `_occt_hlr.py`, `_occt_interop.py`), keeping `cad/kernel/occt.py` a clean facade.
3. **Graceful fallback on non-OCCT backends**: Every `Kernel` protocol method has a full implementation in `OcctKernel`, typed forwarding in `cad/kernel/adapters.py` (`_NativeAdapter`), and either a native implementation or an explicit `KernelError("UNSUPPORTED_OP", op, ...)` in `ManifoldKernel`.
4. **Verified OCP 8.0.1.2 specifics**:
   - OCCT 8.0 replaces legacy `TColgp_*`/`TopTools_*` with `OCP.collections` (`Array1_gp_Pnt`, `Array1_gp_Pnt2d`, `Array2_gp_Pnt`, `Array1_double`, `Array2_double`, `Array1_int`, `HArray1_gp_Pnt`, `List_TopoDS_Shape`, `IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher`).
   - `OCP.RWObj` is **not bound** in `OCP 8.0.1.2` (OBJ export uses `trimesh` over `Tessellation`).
   - `OCP.GCE2d` is an empty stub module in `OCP 8.0.1.2` (2D analytic curves use `OCP.Geom2d` directly, e.g., `Geom2d_Line`, `Geom2d_Circle`, `Geom2d_Ellipse`, `Geom2d_BSplineCurve`, `Geom2d_BezierCurve`, `Geom2d_TrimmedCurve`).

---

## Domain-by-Domain Coverage Summary (Before → After)

| Domain | Total | Before (S / P / M) | After (S / P / M) | Deliberate Skip | Implemented By |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 1. Primitives & 2D/3D Curves | 15 | 5 / 1 / 9 | **15 / 0 / 0** | 0 | T018, T020, F019 |
| 2. Sketching & Planar Operations | 6 | 2 / 2 / 2 | **5 / 0 / 1** | 1 (`Geom2dGcc`) | F013, T020, T021, F019 |
| 3. Fillets & Chamfers | 7 | 1 / 2 / 4 | **6 / 0 / 1** | 1 (`MakeFillet2d`) | T021, T024, F019 |
| 4. Dress-Up & Thin-Wall Features | 7 | 0 / 2 / 5 | **6 / 0 / 1** | 1 (`MakeEvolved`) | T018, T021, F017 |
| 5. NURBS / Freeform Surfaces & Solidify | 7 | 0 / 0 / 7 | **7 / 0 / 0** | 0 | T021, T022, F020 |
| 6. Boolean Operations | 6 | 1 / 0 / 5 | **5 / 0 / 1** | 1 (`CellsBuilder`) | T023, F020 |
| 7. Shape Healing & Repair | 4 | 0 / 0 / 4 | **4 / 0 / 0** | 0 | T022, T023, F020 |
| 8. Projection & Wrap | 3 | 0 / 0 / 3 | **3 / 0 / 0** | 0 | T023, F020 |
| 9. Helices & Threads | 3 | 0 / 0 / 3 | **3 / 0 / 0** | 0 | T020 |
| 10. Defeaturing | 1 | 0 / 0 / 1 | **1 / 0 / 0** | 0 | T023, F020 |
| 11. Mass, Inertia & Geometric Queries | 11 | 4 / 1 / 6 | **11 / 0 / 0** | 0 | F013–F016, T015, T017, T024, F019, F020 |
| 12. 2D HLR & Technical Drawings | 5 | 0 / 0 / 5 | **4 / 0 / 1** | 1 (Interactive 2D UI) | T025, F020 |
| 13. Import / Export & Interoperability | 10 | 1 / 2 / 7 | **8 / 0 / 2** | 2 (GD&T UI, `VrmlAPI`) | T017, T019, T026, F021 |
| 14. Meshing Controls | 3 | 0 / 1 / 2 | **3 / 0 / 0** | 0 | T026, F021 |
| 15. Assembly Kinematics & Joints | 2 | 0 / 0 / 2 | **1 / 0 / 1** | 1 (Numerical IK) | T016, F018 |
| **Total (All Matrix Rows)** | **90** | **14 / 11 / 65** | **82 / 0 / 8** | **8** | **F013–F021, T015–T026** |

---

## Comprehensive OCCT Capability Matrix

### 1. Primitives & 2D/3D Curves

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Box primitive | `BRepPrimAPI_MakeBox` | `supported` | `supported` | T002, T005 | `Kernel.make_box`, `Part.box(..., centered=...)`. |
| Cylinder primitive | `BRepPrimAPI_MakeCylinder` | `supported` | `supported` | T002, T005 | `Kernel.make_cylinder`, `Part.cylinder(..., centered_z=...)`. |
| Cone / Frustum primitive | `BRepPrimAPI_MakeCone` | `supported` | `supported` | T002, T005 | `Kernel.make_cone`, `Part.cone`. |
| Sphere primitive | `BRepPrimAPI_MakeSphere` | `supported` | `supported` | T002, T005 | `Kernel.make_sphere`, `Part.sphere`. |
| Torus primitive (full & partial arc) | `BRepPrimAPI_MakeTorus` | `missing` | `supported` | **T020** | `Kernel.make_torus`, `Part.torus(major_radius, minor_radius, plane, angle_deg)`. |
| Wedge / Frustum-box primitive | `BRepPrimAPI_MakeWedge` | `missing` | `supported` | **T020** | `Kernel.make_wedge`, `Part.wedge(dx, dy, dz, xmin, zmin, xmax, zmax, plane)`. |
| 2D Line, 3-pt Arc, Circle | `BRepBuilderAPI_MakeEdge`, `GC_MakeArcOfCircle`, `gp_Circ` | `supported` | `supported` | T002, T005 | `Line2D`, `Arc2D`, `Circle2D`, `Kernel.make_wire`, `Sketch.line_to`/`arc_to`/`circle`. |
| 2D BSpline / NURBS curve | `GeomAPI_PointsToBSpline`, `GeomAPI_Interpolate`, `Geom_BSplineCurve` | `partial` | `supported` | **T020** | `Spline2D(points, closed, start_tangent, end_tangent)`, `Sketch.spline(...)`. |
| 2D Ellipse & Elliptical Arc | `GC_MakeEllipse`, `GC_MakeArcOfEllipse`, `gp_Elips` | `missing` | `supported` | **T020**, F019 | `Ellipse2D(center, major_radius, minor_radius, rotation_rad, start_rad, end_rad)`, `Sketch.ellipse(...)`. |
| 2D Bezier curve | `Geom_BezierCurve` | `missing` | `supported` | **T020** | `Bezier2D(control_points, weights)` (rational & non-rational), `Sketch.bezier(...)`. |
| 2D Sketch helpers (polygon, rounded rect, mirror, 2D offset, holes) | Pure 2D geometry (`Sketch`) + `BRepOffsetAPI_MakeOffset` | `missing` | `supported` | **T018** | `Sketch.regular_polygon`, `Sketch.rounded_rect`, `Sketch.polygon_hole`, `Sketch.slot_hole`, `Sketch.mirror`, `Sketch.offset`. |
| 3D Line, Arc, Circle, Ellipse | `BRepBuilderAPI_MakeEdge`, `GC_MakeArcOfCircle`, `GC_MakeCircle`, `GC_MakeEllipse`, `GC_MakeArcOfEllipse` | `missing` | `supported` | **T020**, F019 | `Line3D`, `Arc3D`, `Circle3D`, `Ellipse3D`, `Wire3D.line_to`/`arc_to`/`circle`/`ellipse`. |
| 3D BSpline & Bezier curves | `GeomAPI_PointsToBSpline`, `GeomAPI_Interpolate`, `Geom_BSplineCurve`, `Geom_BezierCurve` | `missing` | `supported` | **T020** | `Spline3D` (with optional start/end tangents), `Bezier3D` (with optional weights), `Wire3D.spline`/`bezier`. |
| 3D Helix & Conical Spiral | `Geom_CylindricalSurface`, `Geom_ConicalSurface`, `Geom2d_Line`, `Geom2d_TrimmedCurve`, `BRepBuilderAPI_MakeEdge`, `BRepLib.BuildCurves3d_s` | `missing` | `supported` | **T020** | `Helix3D` (cylindrical & tapered `top_radius`, LH/RH), `Wire3D.helix(...)`. |
| 3D Wires (multi-segment space paths) | `BRepBuilderAPI_MakeWire`, `BRepBuilderAPI_MakePolygon` | `missing` | `supported` | **T020** | `Kernel.make_wire_3d(curves)`, `Wire3D` builder, `capabilities().curves_3d == True`. |

### 2. Sketching & Planar Operations

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Planar Extrude (one-way & symmetric) | `BRepPrimAPI_MakePrism` | `supported` | `supported` | T002, F013 | `Kernel.extrude`, `Part.extrude`, `Sketch.extrude` (winding normalized in F013). |
| Tapered / Drafted Extrude | `BRepFeat_MakeDPrism` / `BRepOffsetAPI_DraftAngle` | `missing` | `supported` | **T021** | `Kernel.extrude(..., draft_angle_rad=...)`, `Part.extrude`/`Sketch.extrude(..., draft_angle_deg=...)`. |
| Revolve (full & partial angle) | `BRepPrimAPI_MakeRevol` | `supported` | `supported` | T002, T005 | `Kernel.revolve`, `Part.revolve`, `Sketch.revolve`. |
| Loft (ruled, smooth, continuity, apex & guide curves) | `BRepOffsetAPI_ThruSections`, `BRepOffsetAPI_MakePipeShell` | `partial` | `supported` | **T020**, F016 | `Kernel.loft(..., guides=, continuity=, smoothing=, check_compatibility=, start_vertex=, end_vertex=, solid=)`, `Part.loft`; `capabilities().loft_with_guides == True`. |
| Sweep / Pipe along 2D or 3D path | `BRepOffsetAPI_MakePipe`, `BRepOffsetAPI_MakePipeShell`, `Law_Linear`, `Law_Interpol`, `BRepFill_TypeOfContact` | `partial` | `supported` | **T020**, F019 | `Kernel.sweep(..., mode=, binormal=, aux_spine=, aux_contact=, transition=, scale_law=, make_solid=)`, `Part.sweep` (multi-section, 2D/3D paths, Frenet/corrected-Frenet/fixed/fixed-binormal/auxiliary spine, scale laws, corner transitions). |
| 2D Geometric Constraint Solver | `Geom2dGcc` | `missing` | `missing` | **Deliberate Skip** | Per `ARCHITECTURE.md` §7, parametric Python expressions replace interactive 2D constraint solvers. |

### 3. Fillets & Chamfers

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Constant-radius fillet | `BRepFilletAPI_MakeFillet` | `supported` | `supported` | T002, **T021** | `Kernel.fillet(..., fillet_shape=...)`, `Part.fillet` (`rational`/`quasi_angular`/`polynomial` + fault diagnostics). |
| Variable-radius fillet (linear & multi-station/law) | `BRepFilletAPI_MakeFillet.Add(r1, r2, E)`, `Add(Array1_gp_Pnt2d, E)`, `Add(Law_Function, E)` | `missing` | `supported` | **T021**, F019 | `Kernel.fillet_variable`, `Part.fillet_variable(edges, r_start, r_end, fillet_shape=...)`; `capabilities().variable_fillet == True`. |
| Tangent edge-chain propagation | `BRepFilletAPI_MakeFillet` + `TopExp.MapShapesAndAncestors_s` | `partial` | `supported` | **T021**, **T024** | `Kernel.tangent_edges`, `Part.tangent_edges`, `EdgeSelector.tangent_chain(...)` for deterministic chain selection. |
| Symmetric & Asymmetric chamfer (`d1`, `d2`) | `BRepFilletAPI_MakeChamfer.Add(d1, d2, E, F)` | `partial` | `supported` | **T021** | `Kernel.chamfer(..., d1, d2, ref_face=...)`, `Part.chamfer` with explicit deterministic `ref_face`. |
| Distance-Angle chamfer | `BRepFilletAPI_MakeChamfer.AddDA(dis, angle, E, F)` | `missing` | `supported` | **T021** | `Kernel.chamfer_angle`, `Part.chamfer_angle(edges, distance, angle_deg, ref_face)`. |
| Robust partial failure diagnostics | `NbFaultyContours()`, `FaultyContour()`, `StripeStatus()`, `NbFaultyVertices()`, `FaultyVertex()`, `ChFiDS_ErrorStatus` | `missing` | `supported` | **T021** | `_diagnose_fillet_failure` populates `KernelError.entity_ids` with failing `EdgeId`s and `ChFiDS_ErrorStatus` diagnostics. |
| 2D planar vertex fillet | `BRepFilletAPI_MakeFillet2d`, `ChFi2d` | `missing` | `missing` | **Deliberate Skip** | Covered pragmatically by `Sketch.rounded_rect()` (T018) + 3D `Part.fillet()`; face-vertex `MakeFillet2d` skipped. |

### 4. Dress-Up & Thin-Wall Features

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Draft angle / tapered faces | `BRepOffsetAPI_DraftAngle` | `partial` | `supported` | T002, **T021** | `Kernel.draft`, `Part.draft` with `_diagnose_draft_failure` (`ProblematicShape()` entity-ID diagnostics). |
| Shell / Hollow solid | `BRepOffsetAPI_MakeThickSolid`, `BRepOffsetAPI_MakeOffsetShape` | `partial` | `supported` | T002, **T021** | `Kernel.shell(..., join=, tolerance=)`, `Part.shell` (`arc`/`intersection` join modes). |
| Thicken surface / shell to solid | `BRepOffset_MakeOffset(..., Thickening=True)`, `BRepOffset_Skin` | `missing` | `supported` | **T021** | `Kernel.thicken(..., symmetric=, join=, tolerance=)`, `Part.thicken`, `Surface.thicken`. |
| 3D Solid Offset (uniform shrink / expand) | `BRepOffsetAPI_MakeOffsetShape` | `missing` | `supported` | **T021** | `Kernel.offset_3d(..., join=, tolerance=)`, `Part.offset_3d`. |
| Ribs / Webs & Grid Patterns | `cad/dsl/features.py` | `missing` | `supported` | **T018** | `Part.rib(sketch, thickness, symmetric=True)`, `Part.pattern_grid(nx, ny, dx, dy, plane=...)`. |
| Standard Holes (through, blind, counterbore, countersink, ISO metric clearance & tapped) | `cad/dsl/features.py` | `missing` | `supported` | **T018**, F017 | `ISO_METRIC_FASTENERS`, `Part.hole`, `Part.counterbore_hole`, `Part.countersink_hole`, `Part.metric_clearance_hole`, `Part.metric_tapped_hole`. |
| Evolved molding profile | `BRepOffsetAPI_MakeEvolved`, `BRepFill_Evolved` | `missing` | `missing` | **Deliberate Skip** | Architectural/molding niche; superseded by `BRepOffsetAPI_MakePipeShell` (T020) + `draft()` (T021). |

### 5. NURBS / Freeform Surfaces & Surface-to-Solid

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| BSpline / NURBS surface (poles, weights, interpolation) | `Geom_BSplineSurface`, `GeomAPI_PointsToBSplineSurface`, `BRepBuilderAPI_MakeFace`, `OCP.collections.Array2_gp_Pnt` / `Array2_double` | `missing` | `supported` | **T022**, F020 | `Kernel.make_bspline_surface`, `Kernel.interpolate_surface`, `Surface.bspline`, `Surface.interpolate`; `capabilities().freeform_surfaces == True`. |
| Bezier surface | `Geom_BezierSurface`, `BRepBuilderAPI_MakeFace` | `missing` | `supported` | **T022** | `Kernel.make_bezier_surface`, `Surface.bezier(poles, weights=...)`. |
| Coons / Gordon boundary-curve patch | `GeomFill_BSplineCurves`, `GeomFill_StretchStyle`, `GeomFill_CoonsStyle`, `GeomFill_CurvedStyle` | `missing` | `supported` | **T022**, F020 | `Kernel.make_coons_surface(..., style=...)`, `Surface.coons(boundaries, style=...)`. |
| N-sided constrained Plate / Filling surface | `BRepOffsetAPI_MakeFilling`, `GeomAbs_C0`, `GeomAbs_G1`, `GeomAbs_G2` | `missing` | `supported` | **T022**, F020 | `Kernel.make_filling_surface(..., continuity=, support_faces=, constraint_points=, degree=)`, `Surface.filling(...)`. |
| Planar, Ruled, Extruded & Revolved open surfaces | `BRepBuilderAPI_MakeFace`, `BRepFill.Face_s`/`Shell_s`, `BRepPrimAPI_MakePrism`, `BRepPrimAPI_MakeRevol` | `missing` | `supported` | **T022** | `Kernel.make_planar_surface`, `make_ruled_surface`, `make_extruded_surface`, `make_revolved_surface`; `Surface.planar`/`ruled`/`extrude`/`revolve`. |
| Sewing open surfaces into shell / closed solid | `BRepBuilderAPI_Sewing`, `BRepBuilderAPI_MakeSolid`, `ShapeFix_Solid` | `missing` | `supported` | **T022**, F020 | `Kernel.sew_shapes(..., tolerance=, make_solid=)`, `Surface.sew`, `Surface.sew_to_solid`. |
| Thicken open surface/shell to solid | `BRepOffset_MakeOffset(..., Thickening=True)` | `missing` | `supported` | **T021**, **T022** | `Kernel.thicken`, `Surface.thicken`, `Part.thicken`. |

### 6. Boolean Operations

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Fuse / Cut / Common (Union, Cut, Intersect) | `BRepAlgoAPI_Fuse`, `BRepAlgoAPI_Cut`, `BRepAlgoAPI_Common` | `supported` | `supported` | T002, T005 | `Kernel.boolean`, `Part.union`, `Part.cut`, `Part.intersect`. |
| Fuzzy Booleans, Gluing Mode, Parallelism & Same-Domain Simplification | `SetFuzzyValue()`, `SetGlue(BOPAlgo_Glue*)`, `SetRunParallel(True)`, `SimplifyResult()` | `missing` | `supported` | **T023** | `Kernel.boolean(..., fuzzy_tol=, glue=, simplify=)`, `Part.union`/`cut`/`intersect`, `GlueMode`; `capabilities().fuzzy_booleans == True`. |
| General Fuse / Splitter (partition solid or face by tools/planes) | `BRepAlgoAPI_Splitter`, `BOPAlgo_Splitter` | `missing` | `supported` | **T023**, F020 | `Kernel.split(..., fuzzy_tol=, keep_merged=)`, `Part.split(*tools, fuzzy_tol=, keep_merged=)`. |
| Exact B-Rep Sectioning / Slicing | `BRepAlgoAPI_Section` | `missing` | `supported` | **T023**, F020 | `Kernel.section(..., approximate=, deflection=)`, `Part.section`, `SectionResult`. |
| Face Imprint (split face with projected wire) | `BRepFeat_SplitShape`, `BRepAlgoAPI_Splitter` | `missing` | `supported` | **T023**, F020 | `Kernel.imprint(..., direction=, fuzzy_tol=)`, `Part.imprint`. |
| Cellular / Multi-Domain Volume Builder | `BOPAlgo_CellsBuilder`, `BOPAlgo_MakerVolume` | `missing` | `missing` | **Deliberate Skip** | Specialized FEA multi-domain cellular topology; `BRepAlgoAPI_Splitter` (T023) covers standard mechanical splitting. |

### 7. Shape Healing & Repair

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| General Shape & Solid Healing | `ShapeFix_Shape`, `ShapeFix_Solid`, `ShapeFix_Shell`, `ShapeFix_Face`, `ShapeFix_Wire` | `missing` | `supported` | **T023**, F020 | `Kernel.heal(...)`, `Part.heal(...)`. |
| Same-Domain Face/Edge Unification | `ShapeUpgrade_UnifySameDomain` | `missing` | `supported` | **T023** | `Kernel.heal(..., unify_same_domain=True)`, `Part.heal(unify_same_domain=True)`. |
| Fix Small Edges / Sliver Faces / Small Solids | `ShapeFix_FixSmallFace`, `ShapeFix_FixSmallSolid`, `ShapeFix_ShapeTolerance`, `ShapeAnalysis_FreeBounds` | `missing` | `supported` | **T023** | `Kernel.heal(..., fix_small_faces=True, tolerance=...)`, `Part.heal(fix_small_faces=True)`. |
| Surface Sewing | `BRepBuilderAPI_Sewing` | `missing` | `supported` | **T022**, **T023** | `Kernel.sew_shapes`, `Surface.sew`/`sew_to_solid`, and `Kernel.heal(..., sew=True)`. |

### 8. Projection & Wrap

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Directional & Normal Projection of Wires onto Faces/Solids | `BRepProj_Projection`, `BRepOffsetAPI_NormalProjection` | `missing` | `supported` | **T023**, F020 | `Kernel.project_wire(wire, target, direction=...)`. |
| Imprint / Split Face with Projected Wire | `BRepFeat_SplitShape`, `BRepAlgoAPI_Splitter` | `missing` | `supported` | **T023**, F020 | `Kernel.imprint`, `Part.imprint`. |
| Cylindrical Wrap & Emboss / Deboss | `Geom_CylindricalSurface`, `Geom2d_*`, `BRepLib.BuildCurves3d_s`, `BRepOffset_MakeOffset`, `BRepAlgoAPI_Fuse`/`Cut` | `missing` | `supported` | **T023**, F020 | `Kernel.wrap_cylinder`, `Part.wrap_cylinder`, `Part.emboss_cylinder(..., deboss=...)`. |

### 9. Helices & Threads

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 3D Helical Wire (cylindrical & conical/tapered, LH/RH) | `Geom_CylindricalSurface`, `Geom_ConicalSurface`, `Geom2d_Line`, `Geom2d_TrimmedCurve`, `BRepLib.BuildCurves3d_s` | `missing` | `supported` | **T020** | `Helix3D`, `Wire3D.helix(pitch, height, radius, plane, top_radius, left_handed, start_angle_deg)`. |
| Swept Thread Profile along Helix | `BRepOffsetAPI_MakePipeShell` with `SetMode(gp_Dir)` / `auxiliary_spine` + `MakeSolid()` | `missing` | `supported` | **T020** | `Kernel.sweep(..., mode="fixed_binormal", binormal=...)` / `aux_spine` along `Helix3D`. |
| Modeled & Cosmetic ISO Metric Threads | `cad/dsl/curves3d.py`, `ISO_METRIC_FASTENERS`, `cad/dsl/features.py` | `missing` | `supported` | **T018**, **T020** | `Part.thread` / `make_iso_thread` (real 3D ISO 68-1 60° external/internal LH/RH threads with lead-in chamfer & radial clearance) + `Part.metric_tapped_hole` for lightweight tap-drill bores. |

### 10. Defeaturing

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Direct Face Removal / Defeaturing (remove fillets, holes, bosses) | `BRepAlgoAPI_Defeaturing` | `missing` | `supported` | **T023**, F020 | `Kernel.defeature(shape, faces, fuzzy_tol=...)`, `Part.defeature`; `capabilities().defeaturing == True`. |

### 11. Mass, Inertia & Geometric Queries

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Volume, Surface Area, Center of Mass, Inertia Tensor | `BRepGProp`, `GProp_GProps` | `supported` | `supported` | T002, T005 | `Kernel.mass_properties`, `Part.mass_properties`, `MassProperties`. |
| Assembly Parallel-Axis Mass Properties & BOM | `cad/dsl/materials.py`, `cad/dsl/assembly.py` | `missing` | `supported` | **T017**, F019 | `Material`, `MATERIALS`, `Part.with_material`, `Part.mass_g`, `Assembly.mass_properties`, `Assembly.bom`, `BillOfMaterials`, `AssemblyMassProperties`, `cad bom`. |
| Bounding Box (exact optimal) | `BRepBndLib.AddOptimal_s`, `Bnd_Box` | `supported` | `supported` | T002, **F015** | `Kernel.bounding_box`, `Part.bbox`, `Assembly.bbox`, `Surface.bbox`, `BBox`. |
| Exact Minimum Distance & Closest Points | `BRepExtrema_DistShapeShape` | `supported` | `supported` | T002, T005 | `Kernel.min_distance`, `Part.min_distance`, `Assembly.check_clearance`, `DistanceResult`. |
| Pairwise Interference & Minimum Clearance | `BRepExtrema_DistShapeShape`, `BRepAlgoAPI_Common` | `partial` | `supported` | F013–F015, **T015** | `Kernel.interference(clearance_tol=...)`, `Assembly.check_interferences`, `expect_min_clearance`, `expect_no_interference`, `expect_clearance`. |
| Principal Moments & Principal Axes of Inertia | `GProp_GProps.PrincipalProperties()`, `GProp_PrincipalProps` | `missing` | `supported` | **T024**, F020 | `Kernel.principal_inertia`, `Part.principal_inertia`, `PrincipalInertia(moments, axes, radii_of_gyration)`. |
| Point-in-Solid Classification (single & batch) | `BRepClass3d_SolidClassifier`, `TopAbs_IN`/`OUT`/`ON` | `missing` | `supported` | **T024**, F020 | `Kernel.classify_point`, `Kernel.classify_points`, `Part.classify_point`, `Part.classify_points`, `Part.contains_point`, `PointClassification`. |
| Closest Point on Shape / Face Projection | `BRepExtrema_DistShapeShape` | `missing` | `supported` | **T024**, F020 | `Kernel.closest_point`, `Part.closest_point(point)` returning `DistanceResult(distance, point_a, point_b)`. |
| Surface Normal, Tangents & Curvature at UV (and Curve Tangent/Curvature) | `BRepAdaptor_Surface`, `BRepLProp_SLProps`, `BRepLProp_CLProps` | `missing` | `supported` | **T024**, F020 | `Kernel.eval_face`, `Kernel.eval_edge`, `Part.eval_face`, `Part.eval_edge`, `SurfaceEval`, `CurveEval`. |
| Face / Edge / Vertex Adjacency & Tangent Edge Chains | `TopExp.MapShapesAndAncestors_s`, `BRepLProp_CLProps` | `missing` | `supported` | **T024**, F020 | `Kernel.adjacent_faces`, `face_edges`, `edge_faces`, `tangent_edges`; `Part.adjacent_faces`/`edges_of_face`/`faces_of_edge`/`tangent_edges`; `FaceSelector.adjacent`/`adjacent_to`/`edges`; `EdgeSelector.faces`/`of_face`/`shared_by`/`tangent_chain`. |
| Self-Intersection & B-Rep Validity Diagnostics | `BRepCheck_Analyzer`, `BOPAlgo_ArgumentAnalyzer` | `supported` | `supported` | T002, **F013**–**F016** | Hardened `Kernel.validate(allow_multi_solid=...)`, `Part.validate`, single-solid & non-manifold edge checks, `ValidationResult`. |

### 12. 2D Hidden Line Removal (HLR) & Technical Drawings

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Exact Analytic 2D HLR Projection (visible, hidden, outline, smooth edges) | `HLRBRep_Algo`, `HLRAlgo_Projector`, `HLRBRep_HLRToShape` (`VCompound`, `HCompound`, `OutLineVCompound`, `OutLineHCompound`, `Rg1LineVCompound`) | `missing` | `supported` | **T025**, F020 | `Kernel.project_hlr`, `Part.project_hlr`, `Assembly.project_hlr`, `HlrProjection`, `HlrEdge2D`; `capabilities().hlr_projection == True`. |
| Sectioned Orthographic Drawing Views | `BRepAlgoAPI_Section` + half-space `BRepAlgoAPI_Cut` + `HLRBRep_Algo` | `missing` | `supported` | **T025**, F020 | `project_hlr(..., section_plane=...)`, `Part.export_svg`/`export_dxf`, `cad export-drawing --section-z`. |
| 2D Vector SVG Technical Drawing Export (single & 3-view + iso sheet) | Pure-Python SVG writer over HLR 2D primitives (`cad/dsl/drawing.py`) | `missing` | `supported` | **T025**, F020 | `write_svg`, `Part.export_svg`, `Assembly.export_svg`, `cad export-drawing --format svg`. |
| 2D Vector DXF Export (and 2D DXF Sketch Import) | Pure-Python ASCII DXF writer/reader (`cad/dsl/drawing.py`) | `missing` | `supported` | **T025**, F020 | `write_dxf`, `Part.export_dxf`, `Assembly.export_dxf`, `Sketch.from_dxf`, `cad export-drawing --format dxf`. |
| Interactive Desktop 2D Drafting Sheet UI | — | `missing` | `missing` | **Deliberate Skip** | Per `ARCHITECTURE.md` §1, no interactive 2D drafting UI; programmatic SVG/DXF generation via T025 serves manufacturing & documentation cleanly. |

### 13. Import / Export & Interoperability

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| STEP Export / Import (flat bodies) | `STEPCAFControl_Writer`/`Reader`, `STEPControl_Reader` | `supported` | `supported` | T002, T005 | `Kernel.export_step`, `Kernel.import_step`, `Part.export_step`, `Part.import_step`, `cad export-step`. |
| XCAF STEP Assembly Hierarchy, Prototype Instancing & Colors | `XCAFDoc_ShapeTool`, `XCAFDoc_ColorTool`, `Quantity_Color` (`Quantity_TOC_sRGB`) | `partial` | `supported` | **T019**, **T017** | `Kernel.export_step(..., colors=, groups=)`, `Assembly.export_step` with prototype instancing & nested subassemblies; `capabilities().step_assembly_io == True`. |
| XCAF STEP AP242 Schema Selection, Materials & Metadata Roundtrip | `Interface_Static`, `XCAFDoc_MaterialTool`, `STEPCAFControl_Writer.SetMaterialMode` | `missing` | `supported` | **T026**, **F021** | `Kernel.export_step(..., materials=, schema=)`, `Kernel.import_step_metadata`, `StepSchema` (`AP242DIS`/`AP214CD`/`AP203`), `ImportedPartInfo`, `cad export --schema` (with conflicting material-density rejection). |
| Full ASME Y14.5 Semantic GD&T / PMI Authoring | `XCAFDoc_DimTolTool`, `XCAFDimTolObjects` | `missing` | `missing` | **Deliberate Skip** | High schema complexity with low near-term agent ROI; defer until manufacturing-tolerance evals demand semantic GD&T frames. |
| IGES Import / Export | `IGESCAFControl_Reader`/`Writer`, `IGESControl_Reader`/`Writer` | `missing` | `supported` | **T026**, **F021** | `Kernel.export_iges`, `Kernel.import_iges`, `Part.export_iges`/`import_iges`, `Assembly.export_iges`, `capabilities().iges_io == True` (with multi-root surface sewing & cavity nesting). |
| Native OCCT `.brep` Import / Export | `BRepTools.Write_s`, `BRepTools.Read_s` | `missing` | `supported` | **T026**, **F021** | `Kernel.export_brep(shape | list[shape])`, `Kernel.import_brep`, `Part.export_brep`/`import_brep`, `capabilities().brep_io == True` (multi-body compound preservation). |
| STL Export (binary/ASCII) & Import | `StlAPI_Writer`, `StlAPI_Reader`, `BRepMesh_IncrementalMesh` | `missing` | `supported` | **T026**, **F021** | `Kernel.export_stl`, `Kernel.import_stl`, `Part.export_stl`/`import_stl`, `Assembly.export_stl`, `cad export --ascii` (watertight non-degenerate sphere meshes, cavity nesting, mixed-mesh guard). |
| glTF / GLB Export | `cad/runtime/artifacts.py:write_glb` + `RWGltf_CafWriter`, `XCAFDoc_VisMaterialTool` | `partial` | `supported` | T004, **T026**, **F021** | `Kernel.export_gltf`, `Assembly.export_gltf`, `write_glb`, `export_model`, `cad export --format glb\|gltf` (PBR colors, hierarchy, atomic staging & sidecar collision protection). |
| OBJ Mesh Export | `trimesh` over `Tessellation` (`OCP.RWObj` absent in OCP 8.0.1.2) | `missing` | `supported` | **T026**, **F021** | `cad export --format obj`, `export_model(..., fmt="obj")` with exact per-body groups, normals, and per-part tessellation. |
| VRML Export | `VrmlAPI` | `missing` | `missing` | **Deliberate Skip** | Obsolete format superseded by glTF/GLB. |

### 14. Meshing Controls

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Global Linear & Angular Deflection | `BRepMesh_IncrementalMesh` | `partial` | `supported` | T002, **T026**, **F021** | `Kernel.tessellate(..., options=MeshOptions(...))`, `cad export --linear-deflection --angular-deflection --relative`. |
| Full `IMeshTools_Parameters` (Relative Mode, Parallel Meshing, MinSize, Interior Deflection, Surface Deflection Control) | `IMeshTools_Parameters`, `BRepMesh_IncrementalMesh(shape, params)` | `missing` | `supported` | **T026** | `MeshOptions(linear_deflection, angular_deflection, relative, in_parallel, min_size, interior_deflection, control_surface_deflection, force_face_deflection)`, `build_mesh_parameters`. |
| Per-Part Adaptive Mesh Quality Override | `Part.with_mesh_quality(...)` → `_worker.py` / `export_stl` / `export_gltf` / `write_glb` | `missing` | `supported` | **T026**, **F021** | `Part.with_mesh_quality(...)`, `ExportMeshOptions` honored consistently across STL, GLB/glTF, OBJ, and viewer tessellation. |

### 15. Assembly Kinematics & Joints

| Capability | Verified OCP 8.0.1.2 Class(es) | Before (`92ce9d7`) | Current (`48e2269`) | Delivered By | Lathe API Symbols & Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Kinematic Joints (`fixed`, `revolute`, `prismatic`, `cylindrical`, `ball`), FK Solver, Named Poses, Motion Sweeps & Grouped Exploded Views | Kernel-agnostic (`cad/dsl/kinematics.py`, `cad/dsl/assembly.py`, `cad/runtime/renderer.py`) | `missing` | `supported` | **T016**, F018 | `Joint`, `Assembly.add_joint`/`add_fixed_joint`/`add_revolute_joint`/`add_prismatic_joint`/`add_cylindrical_joint`/`add_ball_joint`, `define_pose`, `solve_pose`, `verify_poses`, `expect_poses_valid`, `PoseSweepReport`, grouped exploded views. |
| Numerical Inverse Kinematics (IK) & Rigid-Body Dynamics | — | `missing` | `missing` | **Deliberate Skip** | Explicitly deferred per T016; FK + pose sweeps satisfy articulated mechanical design verification. |

### Other OCCT Subsystems Evaluated & Deliberately Skipped

| OCCT Subsystem | Rationale |
| :--- | :--- |
| `AIS`, `V3d`, `OpenGl`, `Graphic3d`, `Prs3d` | OCCT desktop OpenGL viewer stack; Lathe uses headless PyVista/rasterizer + Three.js browser viewer (`ARCHITECTURE.md` §2). |
| `BRepMAT2d` | 2D medial axis / Voronoi skeleton for CAM pocketing and font centerlines; out of scope for B-Rep solid modeling. |
| `BRepGraph` (OCCT 8.0 experimental graph) | Low-level internal topology representation; `TopExp` + `EntityDescriptor` already provide a stable cross-kernel boundary. |
| `OCP.RWObj` | Not compiled/packaged in `cadquery-ocp 8.0.1.2` (verified via import probe); replaced by `trimesh` in T026. |

---

## Completed Expansion Tickets (`T020`–`T026`) & Module Ownership

All seven expansion tickets landed with modular `_occt_*.py` backends and follow-up review hardening (`F016`–`F021`). See [tickets/INDEX.md](tickets/INDEX.md) for the complete ticket log.

| ID | Title | Status | Commit | Dedicated Modules Owned | File |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **T020** | 3D Curves, Helices, Torus/Wedge Primitives, Advanced Pipe/Sweep, Guide-Curve Loft & ISO Threads | Done | `0df9a25` | `cad/kernel/_occt_curves.py`, `cad/dsl/curves3d.py`, `tests/test_curves3d_sweep_loft.py` | [T020](tickets/T020-3d-curves-helices-advanced-sweep-and-loft.md) |
| **T021** | Variable-Radius Fillets, Distance-Angle Chamfers, Fillet Diagnostics, 3D Offset & Surface Thickening | Done | `7bdbb7b` | `cad/kernel/_occt_features.py`, `tests/test_advanced_fillets_offset.py` | [T021](tickets/T021-advanced-fillets-chamfers-offset-and-thicken.md) |
| **T022** | Freeform NURBS/Bezier Surfaces, Coons/Filling Patches & Surface-to-Solid Sewing | Done | `5f9ee74` | `cad/kernel/_occt_surfaces.py`, `cad/dsl/surfaces.py`, `tests/test_surfaces_and_sewing.py` | [T022](tickets/T022-nurbs-surfaces-filling-sewing-and-surface-to-solid.md) |
| **T023** | Fuzzy Booleans, General Splitter, Sectioning, Projection/Wrap/Emboss, Shape Healing & Defeaturing | Done | `4f02e82` | `cad/kernel/_occt_bop.py`, `tests/test_bop_heal_defeature.py` | [T023](tickets/T023-fuzzy-booleans-split-section-projection-healing-and-defeaturing.md) |
| **T024** | Principal Inertia, Point-in-Solid Classification, Surface/Curve Curvature & Topology Adjacency Queries | Done | `b3e2cde` | `cad/kernel/_occt_queries.py`, `tests/test_geometric_queries.py` | [T024](tickets/T024-geometric-queries-curvature-classification-and-adjacency.md) |
| **T025** | 2D Hidden Line Removal (HLR) Projections & Pure-Python SVG / DXF Technical Drawing Export | Done | `24f3aa1` | `cad/kernel/_occt_hlr.py`, `cad/dsl/drawing.py`, `tests/test_hlr_drawings.py` | [T025](tickets/T025-hlr-2d-projections-and-svg-dxf-drawing-export.md) |
| **T026** | Multi-Format Interop (IGES, BREP, STL, glTF, OBJ, AP242 Materials) & Adaptive Meshing Controls | Done | `e087aff` | `cad/kernel/_occt_interop.py`, `tests/test_interop_and_meshing.py` | [T026](tickets/T026-multi-format-interop-xcaf-metadata-and-meshing-controls.md) |
