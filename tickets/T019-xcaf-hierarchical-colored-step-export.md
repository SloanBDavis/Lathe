# T019: Hierarchical Colored XCAF STEP Assembly Export with Prototype Instancing

**Dependencies:** F013, F014 (Audit Wave 3 — parallel with T016)

## Scope

Upgrade `Kernel.export_step()` and `OcctKernel.export_step()` from flat per-body geometry dumps (`tool.AddShape(placed, False)`) to true professional **XCAF AP214/AP242 hierarchical assemblies**:
1. **Shared Prototype Instancing**: when multiple assembly instances reference the same `ShapeId` with different `Mat4` transforms (e.g., 16 axles, 16 drums, and 4 M2 screws in the R21 humanoid hand), add the prototype solid ONCE to the XCAF `ShapeTool` and place each instance via `tool.AddComponent(parent_asm_label, proto_label, TopLoc_Location(trsf))` with its distinct instance name!
2. **Subassembly Hierarchy**: accept optional `groups: Mapping[str, str] | None = None` (e.g., `{"index_proximal": "index", "index_distal": "index", "thumb/cmc": "thumb"}`) so parts are organized under named XCAF subassembly labels inside a root assembly node.
3. **Part Colors**: accept optional `colors: Mapping[str, tuple[float, float, float]] | None = None` and attach sRGB colors via `XCAFDoc_ColorTool` (`XCAFDoc_ColorGen` + `Quantity_Color(r, g, b, Quantity_TOC_sRGB)`) with `writer.SetColorMode(True)` and `writer.SetNameMode(True)`.
4. **Full Backward Compatibility & Round-Trip Verification**:
   - Existing `export_step(parts, path)` calls with 2 positional arguments keep working identically.
   - `OcctKernel.import_step()` round-trips flat, instanced, colored, and hierarchically grouped XCAF STEP files with exact instance names, world placements, and zero volume drift.

## Files to Create / Modify

- `cad/kernel/protocol.py` (modify: extend `Kernel.export_step` signature with optional `colors` and `groups` kwargs)
- `cad/kernel/occt.py` (modify: hierarchical instanced colored XCAF `export_step` + ensure `_read_xcaf` preserves nested assembly instance names cleanly)
- `cad/kernel/manifold.py` (modify: accept optional `colors=None, groups=None` kwargs in `export_step` cleanly)
- `cad/kernel/adapters.py` (modify: forward optional `colors` and `groups` in `_NativeAdapter.export_step`)
- `tests/test_step_xcaf.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/kernel/protocol.py` & `cad/kernel/adapters.py`
- Update `Kernel.export_step`:
  ```python
  def export_step(
      self,
      parts: Mapping[str, tuple[ShapeId, Mat4]],
      path: str,
      *,
      colors: Mapping[str, tuple[float, float, float]] | None = None,
      groups: Mapping[str, str] | None = None,
  ) -> None: ...
  ```
- In `cad/kernel/adapters.py`, pass `colors` and `groups` only when provided (or directly to `_call` while preserving compatibility with 2-arg native bridges).

### 2. `cad/kernel/occt.py`
- In `export_step(self, parts, path, *, colors=None, groups=None)`:
  - Create XCAF document `TDocStd_Document(TCollection_ExtendedString("BinXCAF"))`.
  - Obtain `shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())` and `color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())`.
  - When `len(parts) == 1` and not `groups`:
    - Can either export a single named shape (with transform applied and color set) or a 1-component assembly — exporting a single named shape (or root assembly when `len(parts) > 1` or `groups` is provided) keeps single-part STEP files clean while multi-part assemblies always get a proper XCAF assembly root!
  - For multi-part / grouped assemblies:
    - Create root assembly label `root_asm = shape_tool.NewShape()` named `"assembly"`.
    - Cache prototype labels by `ShapeId`: `proto_labels: dict[ShapeId, TDF_Label] = {}`.
      - When a `ShapeId` is first encountered, register `proto_label = shape_tool.AddShape(self._shapes[handle], False)` and name it after the first instance (or `f"proto_{handle}"` when reused under multiple names).
    - Create nested subassembly labels for any `groups` path (supporting slash-separated nested paths like `"hand/index"` as well as single-level `"index"`):
      - Maintain `asm_labels: dict[str, TDF_Label] = {"": root_asm}`.
      - When adding a new subassembly label `child_asm = shape_tool.NewShape()`, attach it to its parent assembly via `shape_tool.AddComponent(parent_asm, child_asm, TopLoc_Location())` and name it with `TDataStd_Name.Set_s(...)`.
    - For each `(name, (handle, matrix))` in `parts.items()`:
      - Determine `parent_asm = asm_labels[group_path]` where `group_path = (groups or {}).get(name, "")`.
      - Compute `loc = TopLoc_Location(_transform(matrix))`.
      - Call `comp = shape_tool.AddComponent(parent_asm, proto_labels[handle], loc)`.
      - Set component instance name: `TDataStd_Name.Set_s(comp, TCollection_ExtendedString(name, True))`.
      - If `colors` and `name in colors`:
        - Validate 3 finite RGB floats in `[0.0, 1.0]`.
        - Create `Quantity_Color(r, g, b, Quantity_TOC_sRGB)` and attach via `color_tool.SetColor(comp, qcolor, XCAFDoc_ColorGen)` (and if all instances of a prototype share the same color, also set on `proto_label` for maximum viewer compatibility).
    - Call `shape_tool.UpdateAssemblies()`.
    - Configure `STEPCAFControl_Writer`: `writer.SetNameMode(True)`, `writer.SetColorMode(True)`, `writer.Transfer(doc)`, `writer.Write(str(dest))`.
- Verify `_read_xcaf()` handles nested subassemblies + instanced components without dropping instance names (if a leaf component reference has `instance_name`, yield `instance_name`; if an intermediate subassembly reference has a name, keep descending with accumulated `location`!).

### 3. `cad/kernel/manifold.py`
- Update `export_step(self, parts, path, *, colors=None, groups=None) -> None`: accept and ignore optional `colors`/`groups` gracefully (faceted STEP writer remains valid and backward compatible).

### 4. Tests (`tests/test_step_xcaf.py`)
- **Instancing test**: export 10 translated/rotated instances of the same `ShapeId` (`bolt_0` .. `bolt_9`); verify via `STEPCAFControl_Reader` + `XCAFDoc_DocumentTool.ShapeTool_s` that:
  - Exactly 1 prototype solid exists (`IsSimpleShape`) referenced by 10 distinct `IsReference` component labels with exact names `bolt_0` .. `bolt_9`.
  - File size is substantially smaller than 10 duplicated B-Rep solids.
  - `k.import_step(path)` returns all 10 names at exact world centroids with `< 1e-5` volume drift.
- **Hierarchy test**: export 6 parts across 2 subassemblies (`"index"`, `"thumb"`) plus 1 root part (`"chassis"`); verify via XCAF reader that `"index"` and `"thumb"` exist as `IsAssembly` subassembly labels containing their child components, AND `k.import_step(path)` recovers all 7 leaf parts at exact world positions.
- **Color test**: export parts with distinct RGB colors (`(1.0, 0.0, 0.0)`, `(0.0, 0.5, 1.0)`); verify via `XCAFDoc_DocumentTool.ColorTool_s` that colors are stored and read back accurately from the written STEP file.
- **Backward compatibility test**: 2-arg `export_step(parts, path)` still passes all existing tests on both `OcctKernel` and `ManifoldKernel`.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_step_xcaf.py tests/test_kernel_occt.py tests/test_kernel_manifold.py -v
uv run ruff check cad/kernel/protocol.py cad/kernel/occt.py cad/kernel/manifold.py cad/kernel/adapters.py tests/test_step_xcaf.py
```

## Out of Scope

- Do NOT modify `cad/dsl/*`, `cad/runtime/*`, `cad/cli.py`, or `viewer/*` (Assembly & CLI wiring happens in `T017`).
