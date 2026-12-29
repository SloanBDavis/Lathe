# F014: Fix `ManifoldKernel` Single-Solid & Non-Manifold Validation, 2D Sketch Integrity, Rigid Transforms & Interference Parity

**Fixes:** T003, F002
**Dependencies:** F013 (Audit Wave 1 — parallel with F015)

## Problem Summary

Empirical probing of `cad/kernel/manifold.py` (`/workspace/cad-agent-runs/audit-2026-12-29/AUDIT_REPORT.md`) uncovered six concrete correctness and cross-kernel parity bugs:

1. **Multi-solid bodies pass `validate()` (`cad/kernel/manifold.py:598-610`):**
   - `validate()` returns `ValidationResult(valid=True, is_closed_manifold=True, solid_count=2, issues=())` for disjoint unions and split bars. Must enforce `solid_count == 1` by default unless `allow_multi_solid=True`.

2. **Non-manifold edge-touching & vertex-touching solids report `is_closed_manifold=True` (`cad/kernel/manifold.py:598-610`):**
   - Two boxes touching along an edge or single vertex are split into duplicate coinciding vertices by `manifold3d`, so `trimesh.is_watertight` returns `True`!
   - Empirical probing (`probe_r21_si.py §6.2`) confirmed that checking geometric vertex coincidence (`len(np.unique(np.round(mesh.vertices, 7), axis=0)) < len(mesh.vertices)`) and remapped geometric edge incidence (`!= 2`) cleanly catches both edge-touching and vertex-touching non-manifold bodies with zero false positives across boxes, cylinders, spheres, cones, cuts, fillets, and shells.

3. **Self-intersecting 2D bowtie wires and invalid holes silently succeed (`cad/kernel/manifold.py:251-290`):**
   - `CrossSection` silently decomposes self-intersecting bowtie polygons (producing a 2-triangle hourglass solid, `vol=125`) and silently ignores holes outside the outer wire (`vol=500`) or clips holes crossing the outer wire (`vol=429.43`), whereas `OcctKernel` raises `KernelError("INVALID_INPUT")`.

4. **`transform()` performs zero matrix validation (`cad/kernel/manifold.py:424-428`):**
   - Silently accepts 2× uniform scale (`vol=8000`), non-uniform scale (`vol=2000`), shear, and reflection (`det = -1`), violating the `Mat4` rigid SE(3) protocol contract.

5. **`revolve()` angle > 2π, `make_cone(r1 == r2)`, and `mass_properties()` scalar types (`cad/kernel/manifold.py:303-310, 333-355, 616-625`):**
   - `revolve()` clamps `450°` to `360°` instead of rejecting `abs(angle_rad) > 2*pi + 1e-9`.
   - `make_cone(5, 5, 10)` succeeds while `OcctKernel` rejects `r1 == r2`.
   - `mass_properties().center_of_mass` contains `np.float64` objects instead of plain Python `float`s.

6. **`interference()` boundary divergence & missing AABB broad-phase (`cad/kernel/manifold.py:758-770`):**
   - Uses `distance <= clearance_tol`, causing touching boxes (`gap=0, overlap=0`) at `clearance_tol=0.0` to return `[Interference(a, b, 0.0, 0.0)]` (while `OcctKernel` returns `[]`) and `gap=0.25` at `clearance_tol=0.25` to report a violation (while `OcctKernel` returns `[]`).
   - Computes `left ^ right` and `_distance` for all O(N²) pairs without AABB broad-phase pruning.

## Files to Modify

- `cad/kernel/manifold.py` (modify)
- `tests/test_kernel_manifold.py` (modify)

## Concrete Fixes & Interfaces

### `cad/kernel/manifold.py`
1. **Strict `validate(shape: ShapeId, allow_multi_solid: bool = False) -> ValidationResult`:**
   - Compute `mesh = _mesh(body)` and `comps = [c for c in body.decompose() if c.volume() > 0]`, `count = len(comps)`.
   - Check `closed = body.status() == m.Error.NoError and body.num_tri() > 0 and mesh.is_watertight`.
   - Detect non-manifold coinciding vertices & remapped edges:
     - Quantize vertices `pts = np.round(mesh.vertices, 7)`; compute `unique_pts, inv = np.unique(pts, axis=0, return_inverse=True)`.
     - If `len(unique_pts) < len(mesh.vertices)`:
       - Remap undirected edges `edges_geom = np.sort(inv[mesh.edges], axis=1)` and count edge occurrences via `np.unique(..., axis=0, return_counts=True)`.
       - If any edge count `!= 2`, append `"Non-manifold shared edge detected"`; else append `"Non-manifold pinch vertex detected"`.
       - Set `closed = False`.
   - Single-solid check: if `count == 0`, append `"No solids"`; elif `not allow_multi_solid and count != 1`, append `f"Expected 1 connected solid, found {count}"`.
   - Return `ValidationResult(not issues, closed, count, tuple(issues))`.

2. **2D simple-polygon & hole containment validation (`make_wire`, `make_face`):**
   - Add helper `_has_self_intersection(loop: np.ndarray) -> bool`: check all non-adjacent edge pairs `(i, j)` of the closed 2D polygon using bounding-box prefilter + 2D orientation/segment-intersection test (reject proper crossings and collinear overlaps between non-adjacent edges). Call in `make_wire()` for closed loops, raising `ValueError("Self-intersecting 2D wire")`.
   - In `make_face(outer, holes)`:
     - Require `outer_cs = CrossSection([p])` has positive area `outer_area = outer_cs.area() > 0`.
     - Track `accum_holes = CrossSection()`.
     - For each hole loop `h_loop`:
       - Verify `h_cs = CrossSection([_ccw(local[:, :2])])` has `h_cs.area() > 0`.
       - Verify hole is strictly contained inside `outer_cs`: `(h_cs - outer_cs).area() <= 1e-6` AND `(outer_cs - h_cs).area() <= outer_area - h_cs.area() + 1e-5` (also checking `not (h_cs ^ outer_cs).is_empty()`).
       - Verify hole does not intersect outer boundary (no hole vertex lies on or outside outer boundary, and hole does not overlap any previous hole: `(accum_holes ^ h_cs).area() <= 1e-6`).
       - Subtract `section -= h_cs` and union `accum_holes += h_cs`.
       - Raise `ValueError("Invalid hole: must lie strictly inside outer boundary without overlapping")` on violation.

3. **Rigid `transform()`, `revolve()`, `make_cone()`, and `mass_properties()` hygiene:**
   - In `transform(shape, matrix)`: validate `m_arr = np.asarray(matrix, dtype=float).reshape(4, 4)` satisfies `np.isfinite(m_arr).all()`, `np.allclose(m_arr[3], (0, 0, 0, 1))`, `np.allclose(r.T @ r, np.eye(3), atol=1e-5)`, and `np.isclose(np.linalg.det(r), 1.0, atol=1e-5)`, raising `ValueError("Expected a proper rigid transform (det=+1)")` otherwise.
   - In `revolve()`: require `math.isfinite(angle_rad) and 0 < abs(angle_rad) <= math.tau + 1e-9` and `np.isfinite([axis_origin, axis_dir]).all()`.
   - In `make_cone()`: require `math.isfinite(height) and height > 0`, `0 <= r1 < math.inf`, `0 <= r2 < math.inf`, and `r1 != r2`.
   - In `mass_properties()`: convert `center_of_mass` to `tuple(float(x) for x in props.center_mass)` and `inertia` entries to plain Python `float`s.

4. **`interference()` AABB broad-phase & unified boundary semantics:**
   - Validate `math.isfinite(clearance_tol) and clearance_tol >= 0`.
   - Precompute `boxes = {k: self.bounding_box(v) for k, v in parts.items()}` and skip pairs whose AABBs are separated by more than `clearance_tol + 1e-9` along any axis.
   - Compute `overlap = left ^ right`, `overlap_vol = max(0.0, float(overlap.volume()))`, `distance = _distance(left, right, overlap).distance`.
   - Append `Interference(name, other, overlap_vol, distance)` iff `overlap_vol > 1e-6 or (clearance_tol > 0.0 and distance < clearance_tol - 1e-9)`.

### `tests/test_kernel_manifold.py`
- Verify `run_kernel_conformance_suite(ManifoldKernel)` passes all new conformance assertions from `F013`.
- Add explicit regression tests (failing on current `main`, passing after fix):
  - Bowtie 2D polygon raises `KernelError("INVALID_INPUT")`.
  - Hole outside outer wire, hole crossing outer wire, and overlapping holes raise `KernelError("INVALID_INPUT")`.
  - Disjoint 2-box union fails `validate()` by default and passes with `allow_multi_solid=True`.
  - Edge-touching and vertex-touching 2-box unions fail `is_closed_manifold` even with `allow_multi_solid=True`.
  - `transform()` rejects uniform scale, non-uniform scale, shear, and `det=-1` reflection.
  - `revolve()` rejects `450°`; `make_cone(5, 5, 10)` raises `KernelError("INVALID_INPUT")`.
  - `mass_properties().center_of_mass` elements are plain Python `float`s (`type(x) is float`).
  - `interference()` matches `OcctKernel` for `touching_gap_0` and `near_gap_0.25` across `clearance_tol in (0.0, 0.25, 0.5)`.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_kernel_manifold.py -v
uv run ruff check cad/kernel/manifold.py tests/test_kernel_manifold.py
```

## Out of Scope

- Do NOT modify `cad/kernel/protocol.py`, `cad/kernel/occt.py`, or `cad/kernel/adapters.py` (`F013`).
- Do NOT modify `cad/dsl/*`, `cad/runtime/*`, `cad/cli.py`, or `viewer/*` (`F015`).
