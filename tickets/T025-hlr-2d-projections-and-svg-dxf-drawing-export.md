# T025: 2D Hidden Line Removal (HLR) Projections & Pure-Python SVG / DXF Technical Drawing Export

**Dependencies:** T023 (OCCT Coverage Wave 7 — parallel with T026)

## Scope

Unlock OCCT's exact analytic 2D Hidden Line Removal (`HLRBRep_Algo` / `HLRBRep_HLRToShape`) to generate manufacturing-ready 2D vector drawings (SVG & DXF) directly from parametric 3D models — with **zero new PyPI dependencies**:

1. **Analytic 2D HLR Projection (`project_hlr`)**:
   - Project single parts or full assemblies along arbitrary orthographic or isometric view directions (`HLRBRep_Algo` + `HLRAlgo_Projector` + `HLRBRep_HLRToShape`), extracting categorized 2D edge geometry:
     - `visible`: sharp visible edges (`VCompound`) + visible silhouette outlines (`OutLineVCompound`)
     - `hidden`: occluded edges (`HCompound`) + hidden silhouettes (`OutLineHCompound`)
     - `smooth`: optional tangent/G1 transition lines (`Rg1LineVCompound`)
   - Preserve exact analytic primitives where possible (`Line`, `Circle`/`Arc` in 2D projection coordinates, falling back to high-accuracy polyline via `GCPnts_TangentialDeflection` for splines/ellipses).
   - Support **sectioned views**: clip solids by a `SectionPlaneSpec` half-space before HLR and combine with exact `BRepAlgoAPI_Section` cut-plane contours on a dedicated `section` layer!
2. **Pure-Python SVG Drawing Writer (`cad/dsl/drawing.py`)**:
   - Exact 1:1 millimeter coordinate system (`viewBox` + `width="...mm" height="...mm"`).
   - Distinct engineering stroke styles: solid dark visible edges, dashed light hidden edges, thick cut-plane section outlines, optional overall dimension callouts, and **third-angle 3-view + isometric layout sheet** (`front`, `top`, `right`, `iso`).
3. **Pure-Python ASCII DXF Writer & 2D Sketch DXF Importer (`cad/dsl/drawing.py`)**:
   - Standards-compliant ASCII DXF (`ENTITIES` section with `LINE`, `ARC`, `CIRCLE`, `LWPOLYLINE`) organized onto standard CAD layers (`VISIBLE`, `HIDDEN`, `SECTION`, `OUTLINE`) — directly ready for laser cutting, waterjet, CNC CAM, AutoCAD, FreeCAD, and KiCad.
   - Lightweight pure-Python `Sketch.from_dxf(path, layer=None, plane=Plane.xy())` reader supporting closed/open `LINE`, `ARC`, `CIRCLE`, and `LWPOLYLINE` (including bulge arcs!) so agents can import 2D mechanical/PCB profiles directly into parametric sketches.
4. **DSL & CLI Integration**:
   - `Part.export_svg(...)`, `Part.export_dxf(...)`, `Assembly.export_svg(...)`, `Assembly.export_dxf(...)`.
   - CLI `cad export-drawing <model.py> --output out.svg|out.dxf [--view front|top|right|iso|3view] [--hidden] [--section-z Z] [--param KEY=VAL] [--kernel occt]`.

## Files to Create / Modify

- `cad/kernel/_occt_hlr.py` (create — owns OCCT `HLRBRep_Algo` / `HLRBRep_HLRToShape` projection & 2D primitive extraction)
- `cad/kernel/protocol.py` (modify — add `HlrEdge2D`, `HlrProjection` dataclasses & `Kernel.project_hlr()`, add `hlr_projection: bool = False` on `KernelCapabilities`)
- `cad/kernel/occt.py` (modify — thin delegation to `_occt_hlr.py`, set `hlr_projection=True`)
- `cad/kernel/manifold.py` (modify — raise `KernelError("UNSUPPORTED_OP", "project_hlr", ...)`)
- `cad/kernel/adapters.py` (modify — forward `project_hlr`)
- `cad/dsl/drawing.py` (create — pure-Python SVG writer, 3-view sheet composer, ASCII DXF writer, and DXF-to-`Sketch` reader)
- `cad/dsl/sketch.py` (modify — add `Sketch.from_dxf(...)` classmethod delegating to `drawing.py`)
- `cad/dsl/part.py` (modify — add `Part.project_hlr()`, `Part.export_svg()`, `Part.export_dxf()`)
- `cad/dsl/assembly.py` (modify — add `Assembly.project_hlr()`, `Assembly.export_svg()`, `Assembly.export_dxf()`)
- `cad/dsl/__init__.py` (modify — export `HlrEdge2D`, `HlrProjection`, `write_svg`, `write_dxf`)
- `cad/runtime/_worker.py` (modify — add `"export_drawing"` worker action)
- `cad/runtime/sandbox.py` (modify — add `export_model_drawing(...)`)
- `cad/cli.py` (modify — add `cad export-drawing` subcommand with `_check_output_path` collision guard)
- `tests/test_hlr_drawings.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/kernel/protocol.py`
```python
HlrLayer = Literal["visible", "hidden", "outline_visible", "outline_hidden", "smooth", "section"]

@dataclass(frozen=True)
class HlrEdge2D:
    layer: HlrLayer
    kind: Literal["line", "circle", "arc", "polyline"]
    points: tuple[tuple[float, float], ...]   # (start, end) for line; polyline pts for polyline
    center: tuple[float, float] | None = None
    radius: float | None = None
    start_rad: float | None = None
    end_rad: float | None = None

@dataclass(frozen=True)
class HlrProjection:
    edges: tuple[HlrEdge2D, ...]
    bbox_min: tuple[float, float]
    bbox_max: tuple[float, float]

class Kernel(Protocol):
    def project_hlr(
        self,
        shapes: Sequence[ShapeId],
        view_dir: Vec3,
        *,
        up: Vec3 = (0.0, 0.0, 1.0),
        include_hidden: bool = True,
        include_outlines: bool = True,
        include_smooth: bool = False,
        section_plane: Plane | None = None,
        deflection: float = 0.05,
    ) -> HlrProjection: ...
```

### 2. `cad/kernel/_occt_hlr.py` (Verified OCP 8.0.1.2 Implementation)
- Build right-handed projection frame `gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*view_dir), gp_Dir(*x_dir))` (handling `view_dir` parallel to `up` cleanly, matching `renderer.py` camera presets: `front=(0,-1,0)`, `top=(0,0,1)`, `right=(1,0,0)`, `iso=(1,-1,1)`).
- If `section_plane is not None`:
  - Clip input solids with a half-space solid on the negative side of `section_plane` (`BRepAlgoAPI_Cut`), and extract exact section edges via `BRepAlgoAPI_Section` projected into the view frame on layer `"section"`.
- Run:
  ```python
  hlr = HLRBRep_Algo()
  for s in work_shapes:
      hlr.Add(s)
  hlr.Projector(HLRAlgo_Projector(ax2))
  hlr.Update()
  hlr.Hide()
  extractor = HLRBRep_HLRToShape(hlr)
  ```
- For each requested compound (`VCompound`, `OutLineVCompound`, `HCompound`, `OutLineHCompound`, `Rg1LineVCompound`):
  - If `not compound.IsNull()`: call `BRepLib.BuildCurves3d_s(compound)` (required so projected 2D HLR edges have 3D curves in XY plane!).
  - Iterate `TopExp_Explorer(compound, TopAbs_EDGE)`:
    - Inspect `BRepAdaptor_Curve(edge)`:
      - `GeomAbs_Line`: emit exact `HlrEdge2D(layer, "line", (p0_xy, p1_xy))`.
      - `GeomAbs_Circle`: emit exact `"circle"` (if closed) or `"arc"` (with `center`, `radius`, `start_rad`, `end_rad`, and endpoints).
      - All other curves (`BSpline`, `Ellipse`, etc.): sample via `GCPnts_TangentialDeflection(curve, 0.1, deflection)` -> `"polyline"`.
- Compute tight 2D `bbox_min` / `bbox_max` across all emitted edges.

### 3. `cad/dsl/drawing.py`
- `write_svg(projection_or_views, output_path: str | Path, *, margin_mm: float = 10.0, show_hidden: bool = True, show_dims: bool = True, title: str = "") -> Path`:
  - Generates clean, self-contained XML/SVG (`xmlns="http://www.w3.org/2000/svg"`) with millimeter units, flipped Y axis (`svg_y = -y`) so drawings are right-side-up, CSS classes `.visible`, `.hidden` (`stroke-dasharray="2.5,1.5"`), `.section`, `.dims`, and optional 3-view + isometric third-angle grid layout.
- `write_dxf(projection: HlrProjection, output_path: str | Path, *, include_hidden: bool = True) -> Path`:
  - Generates valid AC1015 (AutoCAD 2000) ASCII DXF with `HEADER` (`$INSUNITS = 4` for millimeters!), `TABLES` (`LAYER` definitions for `VISIBLE`, `HIDDEN`, `OUTLINE`, `SECTION`), and `ENTITIES` (`LINE`, `CIRCLE`, `ARC`, `LWPOLYLINE`).
- `read_dxf_to_sketch(path: str | Path, *, layer: str | None = None, plane: Plane = Plane.xy()) -> Sketch`:
  - Parses `LINE`, `CIRCLE`, `ARC`, and `LWPOLYLINE` (with bulge-to-3pt `Arc2D` conversion) into closed outer + inner hole loops on a `Sketch`.

### 4. `cad/cli.py`
- `cad export-drawing <model.py> --output <file.svg|file.dxf> [--view front|back|top|bottom|left|right|iso|3view] [--no-hidden] [--section-z Z] [--param KEY=VAL] [--timeout S] [--kernel occt]`.

## Verification & Tests (`tests/test_hlr_drawings.py`)

- **Analytic HLR Correctness**:
  - Box (`10×20×30`) projected from `iso`: `project_hlr` returns exactly 9 visible edges and 3 hidden edges!
  - Box with a through-hole (`r=3`) projected from `top`: visible edges include exact `"circle"` with `radius ≈ 3.0`; projected from `front`: hidden edges include the 2 vertical bore lines!
  - Cylinder projected from `front`: `include_outlines=True` captures both silhouette generator edges so the 2D projection bbox matches exact `(diameter, height)`.
- **Sectioned HLR**:
  - Hollow pipe sectioned at mid-plane emits `"section"` edges matching inner and outer wall radii.
- **SVG Output**:
  - Export single view and `3view` sheet to SVG, parse with `xml.etree.ElementTree.fromstring()` to verify well-formed SVG XML, millimeter dimensions, visible `<line>`/`<circle>`/`<path>` elements, and dashed hidden elements.
- **DXF Write + Round-Trip Read**:
  - Export a flat slotted bracket's top projection to `.dxf`, verify `$INSUNITS` is `4` (mm) and contains `LINE`/`ARC`/`CIRCLE` entities.
  - Import the exported `.dxf` back via `Sketch.from_dxf(path)` and extrude it: resulting solid passes `validate()` and matches the original bracket's exact volume within `< 1e-2`!
- **CLI E2E**:
  - Run `cad export-drawing model.py --output out.svg --view 3view` and `--output out.dxf --view top` and verify exit code 0 and non-empty valid files.
- **Manifold Fallback**:
  - `ManifoldKernel.project_hlr` raises `KernelError("UNSUPPORTED_OP", ...)`.

## Acceptance Criteria

```bash
uv run pytest tests/test_hlr_drawings.py tests/test_cli_e2e.py -v
uv run ruff check cad/kernel/_occt_hlr.py cad/kernel/protocol.py cad/kernel/occt.py cad/kernel/manifold.py cad/kernel/adapters.py cad/dsl/drawing.py cad/dsl/sketch.py cad/dsl/part.py cad/dsl/assembly.py cad/dsl/__init__.py cad/runtime/_worker.py cad/runtime/sandbox.py cad/cli.py tests/test_hlr_drawings.py
```

## Out of Scope

- Do NOT build an interactive browser 2D drafting UI (`ARCHITECTURE.md` §1).
- Do NOT add external DXF/SVG PyPI dependencies (keep pure Python!).
