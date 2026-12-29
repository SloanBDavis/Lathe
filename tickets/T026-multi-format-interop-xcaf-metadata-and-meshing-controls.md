# T026: Multi-Format Interop (IGES, BREP, STL, glTF, OBJ, AP242 Materials) & Adaptive Meshing Controls

**Dependencies:** T017, T019 (OCCT Coverage Wave 7 — parallel with T025)

## Scope

Complete Lathe's industrial CAD interoperability and adaptive meshing controls across every format supported by `OCP 8.0.1.2` + `trimesh`, without breaking existing STEP or GLB workflows:

1. **XCAF STEP AP242 Schema, Materials & Metadata Round-Trip**:
   - Extend `export_step()` with optional `schema: Literal["AP242DIS", "AP214CD", "AP203"] = "AP242DIS"` (via `Interface_Static.SetCVal_s("write.step.schema", schema)`) and `materials: Mapping[str, tuple[str, float]] | None = None` (`(material_name, density_g_cm3)` attached via `XCAFDoc_MaterialTool.AddMaterial` + `SetMaterial`, with `writer.SetMaterialMode(True)`).
   - Add `import_step_metadata(path)` returning `StepImportResult` with shapes, colors (`XCAFDoc_ColorTool`), materials (`XCAFDoc_MaterialTool`), and subassembly group paths!
2. **Additional Exact & Mesh CAD Formats**:
   - **IGES** import & export (`import_iges`, `export_iges`) via `IGESCAFControl_Reader`/`Writer` with fallback to `IGESControl_Reader`/`Writer`.
   - **Native OCCT `.brep`** lossless import & export (`import_brep`, `export_brep`) via `BRepTools.Write_s` / `BRepTools.Read_s` (exact internal geometry preservation & ultra-fast test fixtures).
   - **STL** binary & ASCII export and import (`export_stl`, `import_stl`) via `StlAPI_Writer` + `BRepMesh_IncrementalMesh` and `StlAPI_Reader`.
   - **glTF / GLB** native XCAF assembly export (`export_gltf`) via `RWGltf_CafWriter` + `XCAFDoc_VisMaterialTool` (alongside existing PickMap-aligned `write_glb` in `cad/runtime/artifacts.py`).
   - **OBJ** mesh export (`export_obj` in runtime/CLI via installed `trimesh` over `Tessellation`, since `OCP.RWObj` is verified absent in `cadquery-ocp 8.0.1.2`).
3. **Adaptive & Per-Part Meshing Controls (`IMeshTools_Parameters`)**:
   - Add frozen `MeshOptions` dataclass in `cad/kernel/protocol.py` (`linear_deflection`, `angular_deflection`, `relative`, `in_parallel`, `min_size`, `interior_deflection`, `control_surface_deflection`, `force_face_deflection`).
   - Upgrade `OcctKernel.tessellate()` to accept optional `options: MeshOptions | None = None` and drive `BRepMesh_IncrementalMesh(shape, IMeshTools_Parameters)`.
   - Add `Part.with_mesh_quality(...)` in `cad/dsl/part.py` so fine parts (threads, gears, micro-features) can request tighter tessellation independently of coarse housings, honored by `_worker.py:_meshes()`.
4. **Unified Multi-Format CLI (`cad export`)**:
   - Add `cad export <model.py> --output <path> [--format auto|step|iges|brep|stl|obj|glb|gltf] [--schema AP242DIS|AP214CD] [--ascii] [--linear-deflection F] [--angular-deflection F] [--relative] [--param KEY=VAL] [--timeout S] [--kernel K]`.
   - Keep `cad export-step` intact and 100% backward compatible.

## Files to Create / Modify

- `cad/kernel/_occt_interop.py` (create — owns IGES, BREP, STL, glTF, XCAF material/schema helpers, `import_step_metadata`, and `IMeshTools_Parameters` meshing helper)
- `cad/kernel/protocol.py` (modify — add `MeshOptions`, `ImportedPartInfo`, extend `tessellate()` and `export_step()` with backward-compatible optional kwargs, add `import_step_metadata`, `export_iges`, `import_iges`, `export_brep`, `import_brep`, `export_stl`, `import_stl`, `export_gltf`, add `iges_io: bool = False`, `brep_io: bool = False` on `KernelCapabilities`)
- `cad/kernel/occt.py` (modify — delegate to `_occt_interop.py`, update `capabilities()`)
- `cad/kernel/manifold.py` (modify — accept optional `options: MeshOptions | None` on `tessellate`, `schema`/`materials` on `export_step`, implement `export_stl` via `trimesh`, raise `KernelError("UNSUPPORTED_OP", ...)` for IGES/BREP/XCAF glTF)
- `cad/kernel/adapters.py` (modify — forward new methods and optional kwargs)
- `cad/dsl/part.py` (modify — add `mesh_options: MeshOptions | None = None`, `Part.with_mesh_quality(...)`, `Part.import_iges()`, `Part.import_brep()`, `Part.export_stl()`, `Part.export_iges()`, `Part.export_brep()`)
- `cad/dsl/assembly.py` (modify — forward `materials` in `Assembly.export_step()`, add `Assembly.export_iges()`, `Assembly.export_stl()`, `Assembly.export_gltf()`)
- `cad/dsl/__init__.py` (modify — export `MeshOptions`)
- `cad/runtime/_worker.py` (modify — honor per-part `part.mesh_options` in `_meshes()`, add `"export_format"` action handling STEP/IGES/BREP/STL/OBJ/GLB/GLTF)
- `cad/runtime/sandbox.py` (modify — add `export_model(...)`)
- `cad/cli.py` (modify — add unified `cad export` subcommand with `_check_output_path` guard)
- `tests/test_interop_and_meshing.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/kernel/protocol.py`
```python
StepSchema = Literal["AP242DIS", "AP214CD", "AP203"]

@dataclass(frozen=True)
class MeshOptions:
    linear_deflection: float = 0.05
    angular_deflection: float = 0.25
    relative: bool = False
    in_parallel: bool = True
    min_size: float | None = None
    interior_deflection: float | None = None
    control_surface_deflection: bool = True
    force_face_deflection: bool = False

@dataclass(frozen=True)
class ImportedPartInfo:
    name: str
    shape_id: ShapeId
    color: tuple[float, float, float] | None = None
    material_name: str | None = None
    density_g_cm3: float | None = None
    group: str | None = None

class Kernel(Protocol):
    def tessellate(
        self,
        shape: ShapeId,
        linear_deflection: float = 0.05,
        angular_deflection: float = 0.25,
        *,
        options: MeshOptions | None = None,
    ) -> Tessellation: ...

    def export_step(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        colors: Mapping[str, tuple[float, float, float]] | None = None,
        groups: Mapping[str, str] | None = None,
        materials: Mapping[str, tuple[str, float]] | None = None,
        schema: StepSchema = "AP242DIS",
    ) -> None: ...

    def import_step_metadata(self, path: str) -> list[ImportedPartInfo]: ...
    def export_iges(self, parts: Mapping[str, tuple[ShapeId, Mat4]], path: str) -> None: ...
    def import_iges(self, path: str) -> dict[str, ShapeId]: ...
    def export_brep(self, shape: ShapeId, path: str) -> None: ...
    def import_brep(self, path: str) -> ShapeId: ...
    def export_stl(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        ascii_mode: bool = False,
        mesh_options: MeshOptions | None = None,
    ) -> None: ...
    def import_stl(self, path: str) -> ShapeId: ...
    def export_gltf(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        colors: Mapping[str, tuple[float, float, float]] | None = None,
        groups: Mapping[str, str] | None = None,
        binary: bool = True,
        mesh_options: MeshOptions | None = None,
    ) -> None: ...
```

### 2. `cad/kernel/_occt_interop.py` (Verified OCP 8.0.1.2 Implementation)
- **Adaptive Meshing (`IMeshTools_Parameters`)**:
  ```python
  params = IMeshTools_Parameters()
  params.Deflection = opts.linear_deflection
  params.Angle = opts.angular_deflection
  params.Relative = opts.relative
  params.InParallel = opts.in_parallel
  params.ControlSurfaceDeflection = opts.control_surface_deflection
  params.ForceFaceDeflection = opts.force_face_deflection
  if opts.min_size is not None:
      params.MinSize = opts.min_size
  if opts.interior_deflection is not None:
      params.DeflectionInterior = opts.interior_deflection
  mesher = BRepMesh_IncrementalMesh(shape, params)
  ```
- **XCAF AP242 Schema & Materials**:
  - Set `Interface_Static.SetCVal_s("write.step.schema", schema)` before creating `STEPCAFControl_Writer` (validating schema is one of `"AP242DIS"`, `"AP214CD"`, `"AP203"`).
  - Attach materials via `mat_tool = XCAFDoc_DocumentTool.MaterialTool_s(doc.Main())`: cache material label by `(mat_name, density)` via `mat_tool.AddMaterial(TCollection_HAsciiString(mat_name), TCollection_HAsciiString(""), density, TCollection_HAsciiString("g/cm3"), TCollection_HAsciiString("MASS"))`, bind to prototype/component via `mat_tool.SetMaterial(label, mat_label)`, and enable `writer.SetMaterialMode(True)`.
  - In `import_step_metadata`: walk XCAF assembly tree tracking `group` path, reading `XCAFDoc_ColorTool.GetColor(...)` (`Quantity_TOC_sRGB`) and `XCAFDoc_MaterialTool.GetMaterial_s(...)` (name + density).
- **IGES**:
  - `export_iges`: `IGESControl_Writer` (unit `"MM"`) adding transformed shapes (`AddShape`), `ComputeModel()`, `Write(path)`.
  - `import_iges`: `IGESControl_Reader`, `ReadFile(path) == IFSelect_RetDone`, `TransferRoots()`, collect solids (or sew faces via `BRepBuilderAPI_Sewing` if IGES contains trimmed surfaces!).
- **BREP**:
  - `export_brep`: `BRepTools.Write_s(shape, str(dest))` (note: check `Write_s(shape, path, Message_ProgressRange())` overload in OCP 8.0.1.2!).
  - `import_brep`: `out = TopoDS_Shape(); BRepTools.Read_s(out, str(src), BRep_Builder())`.
- **STL**:
  - Combine transformed parts into a `TopoDS_Compound`, mesh via `BRepMesh_IncrementalMesh(compound, params)`, write with `StlAPI_Writer` (`writer.ASCIIMode = ascii_mode`, `writer.Write(compound, str(dest))`).
- **glTF / GLB**:
  - Build XCAF document (reusing T019 hierarchy/instancing helper), mesh every prototype with `BRepMesh_IncrementalMesh(proto, params)`, attach PBR colors via `XCAFDoc_VisMaterialTool` (or `XCAFDoc_ColorTool`), write via `RWGltf_CafWriter(TCollection_AsciiString(str(dest)), binary)` + `Perform(doc, file_info, Message_ProgressRange())`.
- **OBJ** (in `cad/runtime/_worker.py`):
  - Tessellate each part (honoring per-part `part.mesh_options`), build a `trimesh.Scene` with named `trimesh.Trimesh(vertices, faces, vertex_normals=normals)` geometries, and export via `scene.export(output_path, file_type="obj")`.

## Verification & Tests (`tests/test_interop_and_meshing.py`)

- **XCAF STEP AP242 Schema & Materials Round-Trip**:
  - Export an `Assembly` with `AL_6061` and `STEEL_304` parts (`schema="AP242DIS"`): verify raw STEP text contains `AP242_MANAGED_MODEL_BASED_3D_ENGINEERING` (or AP242 schema header), and `import_step_metadata(path)` recovers exact body names, RGB colors, material names, and densities!
- **IGES Round-Trip**:
  - Export a filleted cylinder-with-hole to `.iges`, re-import via `import_iges`, verify volume drift `< 0.1%` and valid closed geometry.
- **Native BREP Round-Trip**:
  - Export a complex shelled/filleted part to `.brep`, re-import via `import_brep`, verify **exact** face count, edge count, and volume drift `< 1e-6`!
- **STL Export (Binary & ASCII)**:
  - Export a sphere (`r=10`) with coarse (`linear_deflection=0.5`) vs fine (`linear_deflection=0.02`) `MeshOptions`; parse both with `trimesh.load()` verifying watertight meshes, fine mesh has significantly more triangles and volume error `< 0.1%`, and ASCII STL starts with `solid`.
- **glTF / GLB & OBJ Export**:
  - Export multi-part assembly to `.glb`, `.gltf`, and `.obj`; verify all load cleanly via `trimesh.load()` with non-zero triangles and matching bounding box.
- **Adaptive & Per-Part Meshing**:
  - `MeshOptions(relative=True, in_parallel=True)` and `MeshOptions(linear_deflection=0.01, angular_deflection=0.1)` produce valid `Tessellation` with strictly higher triangle count than coarse `linear_deflection=0.5`.
  - Two identical cylinders in an `Assembly` where one uses `.with_mesh_quality(linear_deflection=0.01)` and the other uses `.with_mesh_quality(linear_deflection=0.5)`: verify `_meshes()` produces significantly more triangles for the high-detail cylinder!
- **CLI E2E**:
  - Test `cad export model.py --output out.stl`, `--output out.iges`, `--output out.brep`, `--output out.obj`, `--output out.glb`, and `--output out.step --schema AP242DIS` all exit 0 and reject `--output model.py` collision!

## Acceptance Criteria

```bash
uv run pytest tests/test_interop_and_meshing.py tests/test_step_xcaf.py tests/test_cli_e2e.py -v
uv run ruff check cad/kernel/_occt_interop.py cad/kernel/protocol.py cad/kernel/occt.py cad/kernel/manifold.py cad/kernel/adapters.py cad/dsl/part.py cad/dsl/assembly.py cad/dsl/__init__.py cad/runtime/_worker.py cad/runtime/sandbox.py cad/cli.py tests/test_interop_and_meshing.py
```

## Out of Scope

- Do NOT implement interactive 2D drawings / HLR (`T025`) or ASME Y14.5 semantic PMI/GD&T authoring (deliberately skipped in `COVERAGE.md`).
