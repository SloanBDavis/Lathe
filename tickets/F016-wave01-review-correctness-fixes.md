# F016: Fix Wave 0+1 Review Findings (OCCT Containment & Vertex Fan, Manifold Edge Contact/Spline OOM/Nested Hole, Loft Holes)

**Fixes:** F013 (`08bdf5a`), F014 (`1c39ed6`), F015 (`c500724`)
**Dependencies:** F013, F014, F015

## Problem Summary

Astra's post-commit correctness review of Wave 0+1 reproduced 7 real edge-case bugs across OCCT, Manifold, and the DSL:

# Lathe Wave 0+1 correctness review

Astra · 2026-12-29 · main at `c500724`

All 143 tests in the five ticket suites passed in a temporary archive of main. Additional native-kernel probes reproduced the failures below. The memory finding follows from allocation sizes. No repository files were edited.

In the reproductions, `B(x,y,z,w,h,d)` means an XY box of size (w,h,d) translated by (x,y,z), in mm. Union the listed boxes in one boolean operation with the first box as target.

## 08bdf5a — F013 · OCCT

VERDICT: FIX_NEEDED

**High — Full containment can escape collision detection** (`cad/kernel/occt.py:782–820`). Build A from the union of `B(0,0,0,10,10,10)` and `B(9,0,0,10,10,10)`. Build B from the union of `B(2,2,2,2,2,2)` and `B(3,2,2,2,2,2)`. Both validate as single solids. The compound distance query returns 2 mm, so the new shortcut skips Common and returns no collision at zero clearance. At 3 mm clearance it would report only a gap. The actual intersection volume is 12 mm³.

Fix `min_distance` for compound results by querying constituent solid pairs with `BRepExtrema_DistShapeShape`, retaining the minimum and its witnesses and stopping at zero. Preserve the existing fallback for shapes without solids. Apply the Common shortcut only to this solid-aware gap. Test both argument orders, require zero distance and 12 mm³ overlap at tolerances 0 and 3, and keep the separated-box no-Common test.

**High — A pinch within one shell passes validation** (`cad/kernel/occt.py:734–757`). Union `B(0,0,0,10,10,10)`, `B(10,10,10,10,10,10)`, `B(1,1,1,3,3,15)` and `B(1,1,13,14,14,3)`. The bridge connects the boxes away from their point contact at (10,10,10). Validation returns valid and closed with one solid. Counting distinct shells misses the two disconnected surface neighborhoods at the vertex.

For each vertex check that incident face corners form one connected fan through edges incident to that vertex. Account for seam uses and degenerate pole edges. Reject disconnected fans with a vertex issue and set `closed=False`. Regression-test the bridged union with both opt-in values and retain sphere and cylinder controls.

## 1c39ed6 — F014 · Manifold

VERDICT: FIX_NEEDED

**High — Partial edge contact passes even on a single solid** (`cad/kernel/manifold.py:753–764`). Union `B(0,0,0,10,10,10)` and `B(10,10,2,5,5,3)`. The shared edge spans z=2 through 5, with no matching endpoints. Validation reports closed and accepts the opt-in. Add `B(1,1,1,3,3,15)`, `B(1,1,13,14,14,3)` and `B(12,12,3,2,2,11)` to that union and default validation also passes with one solid.

Use a spatial index to find potentially contacting mesh edges even when all vertices are unique. Check collinear overlaps and endpoints lying inside other edges. Split at those contacts for geometric incidence and vertex-fan checks, or reject confirmed non-topological contacts directly. Both fixtures must return invalid and open under either policy. Include a positive-gap control.

**Medium — Valid splines can exceed the worker memory limit** (`cad/kernel/manifold.py:155–164,183–190`). A closed spline with 1,500 distinct controls produces 24,000 sampled edges. The two 64-bit arrays from `np.triu_indices` alone require 4,607,424,016 bytes, exceeding the default 4 GiB limit before bounding-box filtering. Loop comparisons also allocate full Cartesian masks.

Generate candidate pairs with a sweep or bounded blocks in both helpers. Preserve adjacency exclusions and exact segment checks. Test a closed 1,500-control circular spline within the worker budget and a crossing between distant blocks.

**Medium — Nested holes below the area threshold disappear** (`cad/kernel/manifold.py:399–412`). Concentric circles with outer radius 10 and hole radii 2 and 0.0005 pass `make_face`. The smaller hole lies wholly inside the first and has area below 1e-6 mm². Their boundaries never cross. OCCT rejects the profile.

Reject a nonempty intersection with accumulated holes regardless of its area, retaining the boundary-contact test. Require `INVALID_INPUT` in both hole orders and accept disjoint small holes.

## c500724 — F015 · DSL and runtime

VERDICT: FIX_NEEDED

**High — Loft can still silently discard requested holes** (`cad/dsl/part.py:164–174`). Use `Sketch(Plane.xy(z)).rect(12,12).rect_hole(2,2,(30,0))` at z=0 and 10. Both backends reject each sketch via `to_face()`, yet `Part.loft` returns a valid solid of 1,440 mm³. The separate cutter misses the outer loft entirely.

After checking matching hole counts, validate every holed section with `s.to_face()` or equivalent `kernel.make_face(outer, holes)` using the same wires before lofting. Propagate invalid-profile errors. Keep the separate inner loft cuts. Add outside, crossing and overlapping hole regressions on both backends alongside the valid hollow case.

**High — Zero-clearance verification inherits the F013 containment failure** (`cad/dsl/context.py:214–230`). With the two OCCT unions above, `expect_clearance(Part(a), Part(b), 0)` records a pass with actual 2.0. The positive distance bypasses the overlap check. Fix the distance at its source as specified under F013. Add a DSL regression requiring a failed expectation with 12 mm³ overlap and verify the cached assembly query and runtime report both retain that collision. No extra unconditional assembly scan is needed.


## Files to Modify

- `cad/kernel/occt.py`
- `cad/kernel/manifold.py`
- `cad/dsl/part.py`
- `cad/dsl/context.py` (only if needed; primary fix is in `occt.py`)
- `tests/test_kernel_occt.py`
- `tests/test_kernel_manifold.py`
- `tests/test_dsl.py`

## Acceptance Criteria

1. Every single reproduction in the review above is turned into a regression test that fails before the fix and passes after.
2. All existing tests in `tests/test_kernel_occt.py`, `tests/test_kernel_manifold.py`, `tests/test_dsl.py`, and `tests/test_sandbox_runtime.py` pass.
3. `uv run --frozen ruff check cad tests` passes with 0 errors.
