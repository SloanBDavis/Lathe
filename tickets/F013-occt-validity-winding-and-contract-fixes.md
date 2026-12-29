# F013: Fix `OcctKernel` Single-Solid & Non-Manifold Validation, 2D Sketch Winding Extrusion, and Kernel Contract Parity

**Fixes:** T001, T002, F001
**Dependencies:** none (Audit Wave 0)

## Problem Summary

First-principles audit and empirical probing against native OCP (`/workspace/cad-agent-runs/audit-2026-12-29/AUDIT_REPORT.md`) confirmed two critical bugs from the R21 humanoid hand build plus four related kernel correctness defects in `cad/kernel/occt.py` and `cad/kernel/protocol.py`:

1. **Multi-solid disconnected bodies pass `validate()` (`cad/kernel/occt.py:667-701`):**
   - Unioning two disjoint boxes or cutting a bar in two produces `ValidationResult(valid=True, is_closed_manifold=True, solid_count=2, issues=())`.
   - A single manufactured part/body must require `solid_count == 1` by default unless explicitly opted in via `allow_multi_solid=True`.
   - Audit of all 19 runnable eval golden models verified 100% of golden bodies have `solid_count == 1`.

2. **2D sketch winding flips extrusion direction (`cad/kernel/occt.py:323-351, 381-398`):**
   - `make_wire(curves, plane)` constructs the 3D wire on `plane` and discards `plane`.
   - `make_face(outer, holes)` calls `BRepBuilderAPI_MakeFace(wire, True)` without a `gp_Pln`, letting OCCT synthesize the face plane normal from the wire's loop winding (CW vs CCW).
   - Consequently, reversing a 2D sketch outline on `Plane((x, 0, 0), X, Y)` (or `Plane.xy()`, `Plane.xz()`, `Plane.yz()`, or tilted planes) flips `+distance` extrusion to `-Plane.normal`, directly contradicting `ManifoldKernel` (which always extrudes along `+Plane.normal`) and causing split/colliding geometry on mirrored lugs.
   - Fix must orient sketch-constructed faces along their explicit `Plane.normal` regardless of 2D winding, while preserving 3D B-Rep face-extrusion semantics (`extrude(pocket_floor.id, d)` must still extrude along the 3D face's outward B-Rep normal).

3. **Non-manifold edge-touching & pinch-vertex solids + self-intersecting 3D shapes report `valid=True, is_closed_manifold=True` (`cad/kernel/occt.py:667-701`):**
   - `validate()` currently checks edge-face adjacency *per shell*, so two solids touching along a single shared edge (4 faces meeting at 1 edge) or pinching at a single shared vertex (2 shells sharing 1 vertex) falsely report `is_closed_manifold=True`.
   - Self-intersecting 3D sweeps (e.g., R=10 circle swept along an R=3 arc) pass `BRepCheck_Analyzer` and report `valid=True`. Empirical probing confirmed `BOPAlgo_ArgumentAnalyzer` (`SelfInterMode=True`) catches this (`HasFaulty()==True`) with 0 false positives across primitives, valid sweeps, and all 82 complex parts of the R21 humanoid hand.

4. **Rigid transform, revolve range, and `interference()` boundary/performance bugs (`cad/kernel/occt.py:165-177, 400-411, 725-755`):**
   - `_transform()` checks `R^T R == I` without checking `det(R) > 0`, accepting reflection matrices (`det = -1`) despite `Mat4` being documented as a rigid SE(3) transform (reflections belong exclusively to `mirror()`).
   - `revolve()` does not bound `abs(angle_rad) <= 2 * math.pi`, silently wrapping `450°` modulo `360°` to `90°` (while `ManifoldKernel` clamps to `360°`).
   - `interference()` runs expensive `BRepAlgoAPI_Common` even when `gap > 1e-6` (where overlap is guaranteed `0.0`), and uses `overlap > 1e-6 or gap < clearance_tol` without floating-point slack at `gap == clearance_tol`.

## Files to Modify

- `cad/kernel/protocol.py` (modify)
- `cad/kernel/adapters.py` (modify)
- `cad/kernel/occt.py` (modify)
- `tests/kernel_conformance.py` (modify)
- `tests/test_kernel_occt.py` (modify)

## Concrete Fixes & Interfaces

### 1. `cad/kernel/protocol.py` & `cad/kernel/adapters.py`
- Update `Kernel.validate` signature (backward compatible default):
  ```python
  def validate(
      self, shape: ShapeId, allow_multi_solid: bool = False
  ) -> ValidationResult: ...
  ```
- Forward `allow_multi_solid: bool = False` in `_NativeAdapter.validate()` in `cad/kernel/adapters.py`.
- Document the unified cross-kernel contracts on `Kernel`:
  - `transform()`: rigid SE(3) matrix only (`finite`, bottom row `(0, 0, 0, 1)`, `R^T R == I`, `det(R) == +1`); reflections must use `mirror()`.
  - `revolve()`: `0 < abs(angle_rad) <= 2 * math.pi + 1e-9`.
  - `interference(parts, clearance_tol=0.0)`:
    - When `clearance_tol == 0.0`, report ONLY colliding pairs with `overlap_volume > 1e-6` (touching parts with `min_distance == 0.0` and `overlap_volume == 0.0` are NOT reported).
    - When `clearance_tol > 0.0`, report any pair with `overlap_volume > 1e-6` OR `min_distance < clearance_tol - 1e-9`.

### 2. `cad/kernel/occt.py`
1. **Plane-aligned sketch face orientation (`make_wire`, `make_face`, `close`):**
   - Maintain `self._wire_planes: dict[WireId, Plane] = {}` (cleared in `close()`).
   - In `make_wire(curves, plane)`: store `self._wire_planes[handle] = plane` and return `handle`.
   - In `make_face(outer, holes)`:
     - Look up `plane = self._wire_planes.get(outer)`.
     - If `plane` is present:
       - Build `frame = _frame(plane)` and `pln = gp_Pln(frame)`.
       - Obtain `outer_wire = self._wires[outer]`. Check its orientation via a temporary planar face `BRepBuilderAPI_MakeFace(outer_wire, True)` (validating `IsClosed_s` and `IsDone()`). If `_normal(tmp_face).Dot(frame.Direction()) < 0`, replace `outer_wire = TopoDS.Wire(outer_wire.Reversed())`.
       - Build `builder = BRepBuilderAPI_MakeFace(pln, outer_wire, True)`.
       - For each `hole` in `holes`: validate `IsClosed_s` and planarity, obtain `inner_wire = BRepTools.OuterWire_s(inner_face)`, orient it opposite to `frame.Direction()` (`if _normal(inner_face).Dot(frame.Direction()) > 0: inner_wire = TopoDS.Wire(inner_wire.Reversed())`), and `builder.Add(inner_wire)`.
     - Verify `BRepCheck_Analyzer(face).IsValid() and _props(face, "face").Mass() > 0` and `_normal(face).Dot(frame.Direction()) > 0` (catching inverted/outside/crossing holes cleanly).
     - Keep `extrude(face, distance, symmetric)` using `_normal(profile)` so extruding any existing 3D B-Rep face (e.g., `pocket_floor` from `F001`) continues to extrude along its exact outward B-Rep normal!

2. **Strict single-solid, global manifold, and self-intersection validation (`validate`):**
   - Signature: `def validate(self, shape: ShapeId, allow_multi_solid: bool = False) -> ValidationResult:`
   - Single-solid check: if `solids` is non-empty and `not allow_multi_solid and len(solids) != 1`: append `f"Expected 1 connected solid, found {len(solids)}"`.
   - Global edge-face manifoldness across `base` (in addition to per-shell checks):
     - Use `TopExp.MapShapesAndAncestors_s(base, TopAbs_EDGE, TopAbs_FACE, global_ef)`.
     - For every non-degenerate edge with `count != 2`, append `f"Non-manifold edge with {count} face uses"` and set `closed = False` (breaking after recording once).
   - Global vertex-shell manifoldness (pinch vertices across shells):
     - Use `TopExp.MapShapesAndUniqueAncestors_s(base, TopAbs_VERTEX, TopAbs_SHELL, global_vs)`.
     - If any vertex has `global_vs.FindFromIndex(i).Size() > 1`, append `f"Non-manifold vertex shared by {n} shells"` and set `closed = False`.
   - Self-intersection check (when `BRepCheck_Analyzer(base).IsValid()` and `solids` is non-empty):
     - Run `BOPAlgo_ArgumentAnalyzer` with `SetShape1(base)`, `SelfInterMode = True`, and all other mode flags (`ArgumentTypeMode`, `SmallEdgeMode`, `RebuildFaceMode`, `TangentMode`, `MergeVertexMode`, `MergeEdgeMode`, `ContinuityMode`, `CurveOnSurfaceMode`) set to `False`.
     - If `analyzer.HasFaulty()`, append `"Self-intersecting geometry detected"`.

3. **Rigid transform, revolve bounds, and `interference()` speedup:**
   - In `_transform(matrix)`: additionally require `np.linalg.det(r) > 0` (i.e. `np.isclose(np.linalg.det(r), 1.0, atol=1e-5)`), raising `ValueError("Expected a proper rigid transform (det=+1)")` for reflections.
   - In `revolve()`: require `abs(angle_rad) <= math.tau + 1e-9`, raising `ValueError("Revolve angle must not exceed 2*pi radians")`.
   - In `interference(parts, clearance_tol=0.0)`:
     - Only run `BRepAlgoAPI_Common` when `gap <= 1e-6`; otherwise set `overlap = 0.0`.
     - Append `Interference(a, b, overlap, gap)` iff `overlap > 1e-6 or (clearance_tol > 0.0 and gap < clearance_tol - 1e-9)`.

### 3. `tests/kernel_conformance.py` & `tests/test_kernel_occt.py`
- Update `tests/kernel_conformance.py` to test across all backends:
  - CW and CCW rectangles on `Plane.xy()`, `Plane.xz()`, `Plane.yz()` extrude identically along `+Plane.normal`.
  - Disjoint 2-box union returns `validate(u).valid is False` and `solid_count == 2`, while `validate(u, allow_multi_solid=True).valid is True`.
  - Edge-touching and vertex-touching 2-box unions return `is_closed_manifold is False` (even with `allow_multi_solid=True`).
  - `transform()` rejects reflection (`det=-1`), uniform scaling, and shear with `KernelError("INVALID_INPUT")`.
  - `revolve()` rejects `angle_rad = 2.5 * pi` with `KernelError("INVALID_INPUT")`.
  - `interference()` with touching boxes (`gap=0, overlap=0`) returns `[]` for `clearance_tol=0.0` and reports the pair for `clearance_tol=0.25`; boxes with `gap=0.25` return `[]` for `clearance_tol=0.25` and report the pair for `clearance_tol=0.5`.
- Add dedicated regression tests in `tests/test_kernel_occt.py` (all failing on current `main` before this fix):
  - Exact R21 `lug()` CW vs CCW outline on `Plane((x, 0, 0), (1, 0, 0), (0, 1, 0))` with hole extrudes along `+X` for both `+9` and `-9` lengths.
  - Existing 3D B-Rep face extrusion (`pocket_floor`, bottom face `-Z`, side face `-X`) still extrudes along outward face normal.
  - Disjoint union and cut-split bar fail `validate()` by default and pass with `allow_multi_solid=True`.
  - Edge-touching and vertex-touching 2-box unions fail `is_closed_manifold` even with `allow_multi_solid=True`.
  - Tight self-intersecting sweep (R=10 circle along R=3 arc) fails `validate()` with `"Self-intersecting"`.
  - `transform()` with `det=-1` reflection raises `KernelError("INVALID_INPUT")`.
  - `revolve()` with `450°` raises `KernelError("INVALID_INPUT")`.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_kernel_protocol.py tests/test_kernel_occt.py -v
uv run python -c "
import math
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import Arc2D, Circle2D, KernelError, Line2D, Plane, mat4_translate

k = OcctKernel()

# 1. CW vs CCW winding on Plane((5,0,0), X, Y) both extrude along +X
pl = Plane((5, 0, 0), (1, 0, 0), (0, 1, 0))
ccw = [(0, 0), (10, 0), (10, 6), (0, 6)]
cw = list(reversed(ccw))
for pts in (ccw, cw):
    w = k.make_wire([Line2D(pts[i], pts[(i+1)%4]) for i in range(4)], pl)
    s = k.extrude(k.make_face(w), 4.0)
    bb = k.bounding_box(s)
    assert abs(bb.min_pt[0] - 5.0) < 1e-5 and abs(bb.max_pt[0] - 9.0) < 1e-5

# 2. Multi-solid rejected by default, allowed with opt-in
b1 = k.make_box(10, 10, 10, Plane.xy())
b2 = k.transform(k.make_box(10, 10, 10, Plane.xy()), mat4_translate(30, 0, 0))
u = k.boolean('union', b1, [b2])
assert not k.validate(u).valid and k.validate(u).solid_count == 2
assert k.validate(u, allow_multi_solid=True).valid

# 3. Non-manifold edge & vertex touch rejected even with allow_multi_solid=True
u_edge = k.boolean('union', b1, [k.transform(b1, mat4_translate(10, 10, 0))])
assert not k.validate(u_edge, allow_multi_solid=True).is_closed_manifold
u_vert = k.boolean('union', b1, [k.transform(b1, mat4_translate(10, 10, 10))])
assert not k.validate(u_vert, allow_multi_solid=True).is_closed_manifold

# 4. Self-intersecting sweep rejected
sw = k.sweep(
    k.make_face(k.make_wire([Circle2D((0, 0), 10.0)], Plane.xz())),
    k.make_wire([Arc2D((0, 0), (3, 3), (6, 0))], Plane.xy()),
)
assert not k.validate(sw).valid

# 5. Reflection transform & revolve > 2*pi rejected
try:
    k.transform(b1, (-1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1))
    raise AssertionError('Expected KernelError')
except KernelError as exc:
    assert exc.code == 'INVALID_INPUT'

k.close()
print('ALL F013 CHECKS PASSED')
"
uv run ruff check cad/kernel/protocol.py cad/kernel/adapters.py cad/kernel/occt.py tests/kernel_conformance.py tests/test_kernel_occt.py
```

## Out of Scope

- Do NOT modify `cad/kernel/manifold.py` (handled in `F014`).
- Do NOT modify `cad/dsl/*`, `cad/runtime/*`, `cad/cli.py`, or `viewer/*`.
