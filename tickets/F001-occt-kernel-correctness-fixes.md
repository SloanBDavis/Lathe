# F001: Fix `OcctKernel` Face Orientation Collisions, Outward Shell, Validation & XCAF Instance Names

**Fixes:** T002 (commit `d902571321dd1d3de6a2e952121ee31f90acfaea`)
**Dependencies:** T002

## Problem Summary

Review and verification of `cad/kernel/occt.py` from `T002` (`d902571321dd1d3de6a2e952121ee31f90acfaea`) uncovered four concrete correctness bugs:

1. **Face orientation handle collision in `_register` / `_faces` arena (`cad/kernel/occt.py:259-294`):**
   - `OcctKernel._register` keys handles solely by `self._reverse.Add(shape)` where `self._reverse` uses `TopTools_ShapeMapHasher` (`IsSame`, which ignores `TopAbs_Orientation`).
   - When `boolean("cut", box, [cutter])` creates a cavity whose face shares the same underlying `TopoDS_TShape` as a face of `cutter` with `TopAbs_REVERSED` orientation (e.g. a pocket floor whose outward normal is `(0, 0, +1)` vs. the cutter's bottom face with `(0, 0, -1)`), `_register` returns the cutter face's existing `FaceId` and `arena.setdefault(handle, shape)` keeps the cutter's opposite-orientation `TopoDS_Face`.
   - As a result:
     - `entities(pocket, "face")` reports `normal_or_axis == (0, 0, +1)` for the pocket floor, yet `extrude(pocket_floor.id, 2.0)` extrudes **downward** into the solid (`z in [3, 5]`) instead of upward (`z in [5, 7]`).
     - Two oppositely oriented faces collide on the same `FaceId`, and `last_face_history()` maps `H -> (H,)` instead of mapping a distinct new `FaceId` to its source tool `FaceId`.

2. **Closed outward `shell(..., open_faces=[], thickness < 0)` produces an inside-out negative-volume solid (`cad/kernel/occt.py:451-471`):**
   - `shell()` documents `"Positive wall thickness offsets inward, negative outward."`
   - When `open_faces` is empty and `thickness < 0` (e.g. `k.shell(box, [], -1.0)` on a `20x20x10` box), `BRepOffsetAPI_MakeThickSolid.MakeThickSolidByJoin(base, [], -thickness, 1e-5)` returns an inverted solid (`volume ≈ -5761.27`). `BRepAlgoAPI_Cut(result, base)` then produces a solid with negative volume (`-5761.27` instead of `≈ +1761.27`), and `shell()` skips the volume check because it only checks `if thickness > 0:`.

3. **`validate()` misses non-manifold shells and negative-volume (inside-out) solids (`cad/kernel/occt.py:571-583`):**
   - `T002` requires `validate()` to verify closed manifold shells (`BRep_Tool.IsClosed_s` / edge-face adjacency check).
   - Currently `validate()` only checks `BRep_Tool.IsClosed_s(s)`, which is a stored flag and does not verify edge-face manifoldness (every non-degenerate edge in each shell adjacent to exactly 2 face half-edges) or positive solid volume.
   - Consequently:
     - A non-manifold shell with an internal partition face (3 faces sharing edges) falsely reports `is_closed_manifold=True`.
     - An inside-out solid with negative volume (`-5761.27`) falsely reports `valid=True, is_closed_manifold=True, solid_count=1, issues=()`.

4. **XCAF STEP assembly component instance names dropped in `import_step()` + minor input/fallback gaps (`cad/kernel/occt.py:176-179, 372-378, 799-825`):**
   - In `_read_xcaf()`, `visit()` overwrites `label = target` for `IsReference_s(label)` before reading `TDataStd_Name`, discarding component instance names (e.g. `bolt_left`, `bolt_right` referencing prototype `bolt` are imported as `bolt`, `bolt_2`).
   - `revolve()` does not validate finiteness of `axis_origin`/`axis_dir`, so `axis_dir=(float("nan"), 0, 1)` returns an invalid shape instead of raising `KernelError("INVALID_INPUT", "revolve", ...)`.
   - `_bbox()` omits the `BRepBndLib.Add_s` fallback when `AddOptimal_s` leaves `box.IsVoid()` (required by `T002`).

## Files to Modify

- `cad/kernel/occt.py` (modify)
- `tests/test_kernel_occt.py` (modify)

## Concrete Fixes & Interfaces

### `cad/kernel/occt.py`
1. **Orientation-aware handle registration (`_register`, `_selection`, `_feature`):**
   - Key `_ids` by `(is_same_index, shape.Orientation())` (while keeping `self._reverse = ShapeMap()` for `IsSame` grouping) so oppositely oriented faces/edges receive distinct handles and `self._faces[handle]` always preserves the exact `TopoDS_Face` orientation matching `EntityDescriptor.normal_or_axis`.
   - Update `_selection(shape, kind, handles)` to match sub-shapes by `(self._reverse.FindIndex(item), item.Orientation())`.
   - Update `_feature()`'s `record(item, source)` so that an output face matching `item` by `IsSame` (even when its orientation reversed, as in a boolean cut cavity) records `source` in `last_face_history()`.

2. **Closed outward `shell()` (`shell`):**
   - When `open_faces` is empty, use `BRepOffsetAPI_MakeOffsetShape` (`PerformByJoin(base, -thickness, 1e-5)`) — or ensure the offset solid has positive volume before cutting — so both `thickness > 0` (inward cavity, `0 < vol < base_vol`) and `thickness < 0` (outward shell, `vol > 0`) produce valid positive-volume hollow solids with accurate `last_face_history()`.
   - Validate positive volume for both inward and outward shells, raising `KernelError("SHELL_FAILED", "shell", ...)` if invalid or non-positive.

3. **Manifold & orientation verification in `validate()` (`validate`):**
   - For each shell in `_subshapes(base, "shell")`, verify `BRep_Tool.IsClosed_s(shell)` AND check edge-face adjacency via `TopExp.MapShapesAndAncestors_s(shell, TopAbs_EDGE, TopAbs_FACE, ef_map)` ensuring every non-degenerate edge has adjacency count `== 2` (seam edges appear twice in OCCT's ancestor list, open boundary edges have count `1`, non-manifold edges have count `>= 3`). Record a clear issue and set `is_closed_manifold = False` when violated.
   - Verify each solid in `_subshapes(base, "solid")` has strictly positive volume (`_props(solid, "solid").Mass() > 0`); otherwise append an issue (e.g. `"Inverted or zero-volume solid"`) and mark `valid = False`.

4. **XCAF instance names, `revolve` finiteness, and `_bbox` fallback:**
   - In `_read_xcaf()`, read the component reference label's `TDataStd_Name` before resolving `label = target`, preferring the instance name when non-empty and falling back to the referred shape's name (and when descending into a nested named assembly, preserve leaf/instance naming without losing prototype fallback).
   - In `revolve()`, require `np.isfinite([axis_origin, axis_dir]).all()` (and nonzero `axis_dir`) so NaN/Inf axis arguments raise `KernelError("INVALID_INPUT", "revolve", ...)`.
   - In `_bbox()`, fall back to `BRepBndLib.Add_s(shape, box)` if `box.IsVoid()` after `AddOptimal_s`.

### `tests/test_kernel_occt.py`
Add explicit regression tests covering all four fixes:
- Boolean cut pocket floor has a distinct `FaceId` from the cutter face, `last_face_history()` maps `pocket_floor.id` to `(cutter_bottom.id,)`, and `extrude(pocket_floor.id, 2.0)` extrudes along `+Z` (`z in [5, 7]`).
- `shell(box, [], -1.0)` (closed outward shell) produces a valid solid with positive volume (`≈ 1761.27` for a `20x20x10` box) and valid `last_face_history()`.
- `validate()` returns `is_closed_manifold=False` / `valid=False` for a non-manifold shell with an internal partition face (3 faces per edge) and returns `valid=False` for an inverted negative-volume solid.
- `import_step()` preserves distinct XCAF component instance names (`bolt_left`, `bolt_right`) when multiple instances reference a single prototype solid.
- `revolve()` with `NaN` `axis_dir` raises `KernelError("INVALID_INPUT", "revolve", ...)`.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_kernel_occt.py -v
uv run python -c "
import math, tempfile, pathlib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDataStd import TDataStd_Name
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.TopLoc import TopLoc_Location
from OCP.gp import gp_Trsf, gp_Vec
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import KernelError, Line2D, Plane, mat4_translate

k = OcctKernel()

# 1. Pocket floor extrudes along its outward normal (+Z), with distinct FaceId and provenance
box = k.make_box(20, 20, 10, Plane.xy())
cutter = k.transform(k.make_box(10, 10, 10, Plane.xy(5)), mat4_translate(5, 5, 0))
cutter_bottom = [f for f in k.entities(cutter, 'face') if abs(f.centroid[2] - 5.0) < 1e-4][0]
pocket = k.boolean('cut', box, [cutter])
hist = k.last_face_history()
pocket_floor = [
    f for f in k.entities(pocket, 'face')
    if abs(f.centroid[0] - 10) < 1e-4 and abs(f.centroid[1] - 10) < 1e-4 and abs(f.centroid[2] - 5) < 1e-4
][0]
assert pocket_floor.id != cutter_bottom.id
assert hist[pocket_floor.id] == (cutter_bottom.id,)
boss = k.extrude(pocket_floor.id, 2.0)
bb = k.bounding_box(boss)
assert abs(bb.min_pt[2] - 5.0) < 1e-5 and abs(bb.max_pt[2] - 7.0) < 1e-5

# 2. Closed outward shell produces valid positive volume
sh_out = k.shell(box, [], -1.0)
assert k.validate(sh_out).valid
assert 1700.0 < k.mass_properties(sh_out).volume < 1850.0

# 3. validate() rejects non-manifold partitioned shell and inverted solid
sew = BRepBuilderAPI_Sewing()
for f in k._items(box, 'face'):
    sew.Add(f)
mid = k.make_face(k.make_wire([
    Line2D((0, 0), (20, 0)), Line2D((20, 0), (20, 10)),
    Line2D((20, 10), (0, 10)), Line2D((0, 10), (0, 0)),
], Plane.yz(10)))
sew.Add(k._faces[mid])
sew.Perform()
nm_id = k._store(sew.SewedShape())
assert not k.validate(nm_id).is_closed_manifold

inv_id = k._store(k._shapes[box].Reversed())
assert not k.validate(inv_id).valid

# 4. XCAF assembly instance names preserved
with tempfile.TemporaryDirectory() as d:
    doc = TDocStd_Document(TCollection_ExtendedString('BinXCAF'))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    asm = tool.NewShape()
    proto = tool.AddShape(k._shapes[box], False)
    TDataStd_Name.Set_s(proto, TCollection_ExtendedString('bolt', True))
    for name, dx in [('bolt_left', 0.0), ('bolt_right', 50.0)]:
        tr = gp_Trsf(); tr.SetTranslation(gp_Vec(dx, 0, 0))
        comp = tool.AddComponent(asm, proto, TopLoc_Location(tr))
        TDataStd_Name.Set_s(comp, TCollection_ExtendedString(name, True))
    tool.UpdateAssemblies()
    p = pathlib.Path(d) / 'asm.step'
    w = STEPCAFControl_Writer()
    w.SetNameMode(True)
    assert w.Transfer(doc) and w.Write(str(p))
    loaded = k.import_step(str(p))
    assert set(loaded.keys()) == {'bolt_left', 'bolt_right'}

# 5. NaN axis_dir in revolve raises KernelError(INVALID_INPUT)
prof = k.make_face(k.make_wire([
    Line2D((2, 0), (5, 0)), Line2D((5, 0), (5, 6)),
    Line2D((5, 6), (2, 6)), Line2D((2, 6), (2, 0)),
], Plane.xz()))
try:
    k.revolve(prof, (0, 0, 0), (float('nan'), 0, 1), math.pi / 2)
    raise AssertionError('Expected KernelError')
except KernelError as exc:
    assert exc.code == 'INVALID_INPUT' and exc.op == 'revolve'

k.close()
print('ALL F001 CHECKS PASSED')
"
uv run ruff check cad/kernel/occt.py tests/test_kernel_occt.py
```

## Out of Scope

- Do NOT modify `cad/kernel/protocol.py` or `cad/kernel/__init__.py`.
- Do NOT modify other kernels, runtime, DSL, viewer, or evals.
