# F002: Fix `ManifoldKernel` Hole Winding, 3D Loft Alignment, Boolean Cylinder Classification, Non-Orthogonal Draft & Axis-Crossing Revolve

**Fixes:** T003 (commit `d832c415496ed0afaea59bff006302e7339968ab`)
**Dependencies:** T003

## Problem Summary

Review and verification of `cad/kernel/manifold.py` from `T003` (`d832c415496ed0afaea59bff006302e7339968ab`) uncovered five concrete geometric correctness bugs:

1. **`make_face()` silently drops holes defined on an opposite-normal coplanar plane (`cad/kernel/manifold.py:255-268`):**
   - `make_face()` projects each hole loop into the outer plane's local 2D frame and runs `section -= CrossSection(local[:, :2])`.
   - When the hole's plane has the opposite normal (`-plane.normal`), `local[:, :2]` has clockwise (negative) signed area. Because `manifold3d.CrossSection` defaults to `FillRule.Positive`, a CW contour evaluates to an empty cross-section, so `section -= ...` silently becomes a no-op and the hole disappears (e.g. a `10x10x5` plate with an `r=2` hole on `Plane((0,0,0), (0,0,-1), (1,0,0))` extrudes to volume `500.0` instead of `437.17`).

2. **`loft()` aligns contour seams in local 2D coordinates and ignores 3D winding, twisting or failing between differently oriented planes (`cad/kernel/manifold.py:327-357`):**
   - `loft()` aligns each layer's starting vertex using local 2D coordinates `delta = p - p.mean(axis=0)` against `q[0] - q.mean(axis=0)` and assumes all layers wind in the same 3D direction.
   - Lofting a `4x4` square at `z=0` (`Plane.xy(0)`) to an identical `4x4` square at `z=10` with `x_dir=(0, 1, 0)` twists the loft 90° into a pinched hourglass (`volume = 53.33` instead of `160.0`; `OcctKernel` produces `160.0`).
   - Lofting the same square to `Plane((0, 0, 10), (0, 0, -1), (1, 0, 0))` (opposite normal) stitches oppositely wound 3D loops and fails with `KernelError("INVALID_INPUT", "loft", "Empty or invalid result (No error)")` (`OcctKernel` produces `160.0`).

3. **`_surface()` / `_radius()` misclassifies boolean-trimmed cylindrical faces as `"nurbs"` and drops `radius` (`cad/kernel/manifold.py:805-828`):**
   - `ManifoldKernel` builds cylinders with 64 segments, whose chordal sagitta is `1 - cos(pi/64) ≈ 1.204e-3`.
   - `_radius()` rejects any vertex set with `np.ptp(radii) >= max(1e-7, radii.mean() * 1e-5)` — 120× tighter than the 64-segment chord sagitta.
   - Whenever a boolean operation intersects a cylinder (e.g. a keyway cut into a shaft, two unioned cylindrical bosses, or a cross-drilled cylinder), intersection vertices sit on the flat chords (`rel_ptp ≈ 2.4e-4` to `1.2e-3`), causing `_surface()` to return `("nurbs", normals[0], None)` instead of `("cylinder", axis, radius)`. This breaks `.faces().cylindrical()` / `.radius(...)` selectors and hole/cylinder inventory verification required by `ARCHITECTURE.md` §4–5.

4. **`draft()` produces wrong draft angles and volumes when drafting adjacent non-orthogonal planar faces (`cad/kernel/manifold.py:685-709`):**
   - `draft()` loops over drafted faces and independently accumulates `points[indices] += heights[indices, None] * math.tan(angle_rad) * outward`.
   - At any vertex shared by two adjacent drafted faces with non-orthogonal normals (`n1 · n2 != 0`), summing `outward_1 + outward_2` projects onto each face normal as `1 + n1 · n2` instead of `1.0`.
   - Drafting all 6 side faces of a regular hexagonal prism (`R=10, h=10`, `angle=atan(0.1)`) inflates the draft slope by `1.5×` (`volume = 3074.06` instead of exact `2909.62`, +5.6% error); drafting a regular triangular prism halves the draft slope (`0.5×`).

5. **`revolve()` silently clips profiles straddling the revolve axis (`cad/kernel/manifold.py:307-325`):**
   - When a profile extends onto both sides of the revolve axis (e.g. `x in [-2, 5]` in `Plane.xz()` revolved around `+Z`), `Manifold.revolve` silently discards the `x < 0` half and returns a clipped solid (`volume = 470.48`) instead of raising `KernelError("INVALID_INPUT", "revolve", ...)` (matching `OcctKernel`).

## Files to Modify

- `cad/kernel/manifold.py` (modify)
- `tests/test_kernel_manifold.py` (modify)

## Concrete Fixes & Interfaces

### `cad/kernel/manifold.py`
1. **Normalize hole winding in `make_face()`:**
   - After projecting each hole loop into the outer plane's 2D coordinates `local[:, :2]`, ensure positive (CCW) signed area (reversing vertex order if signed area `< 0`) before calling `section -= CrossSection([local_2d])`.

2. **Align 3D winding and seam correspondence in `loft()`:**
   - Compute world 3D coordinates for each resampled contour (`_world(...)`), and align each subsequent layer against the previous layer in **world 3D space** rather than local 2D space:
     - Check whether reversing a contour reduces its 3D alignment cost / matches the previous contour's 3D winding direction (using Newell normal / mean cross-product alignment against the previous contour), reversing the contour (and keeping end-cap 2D triangulation vertex ordering consistent with the final stitched loop!) when opposite.
     - Choose the cyclic roll offset `start` that minimizes total 3D squared distance `((np.roll(cur_3d, -s, axis=0) - prev_3d) ** 2).sum()` across shifts `s`.

3. **Facet-aware cylinder recognition in `_surface()` / `_radius()`:**
   - Allow chordal sagitta tolerance when classifying faceted cylindrical surfaces in `_surface()` (e.g., `rel_tol ~ 2.5e-3` for 64-segment chord sagitta `1.2e-3`, or fit the circle to face tangent planes / triangle planes perpendicular to `axis` so chord vertices have zero residual and the true circumradius is recovered accurately).
   - Ensure non-circular smooth curves (such as an extruded ellipse with `rx=5, ry=4`) are still rejected as `"nurbs"` rather than `"cylinder"`.

4. **Exact plane-intersection vertex displacement in `draft()`:**
   - Collect all drafted faces incident to each mesh vertex `v`, and solve the per-vertex linear constraint `outward_i · disp = h_v * math.tan(angle_rad)` in the plane orthogonal to `pull` (e.g., `np.linalg.lstsq` over the unique incident drafted `outward_i` vectors for vertex `v`, with `disp` constrained perpendicular to `pull`).
   - This reduces to `outward_1 + outward_2` for orthogonal box corners while giving exact plane intersections and exact draft angles for arbitrary dihedral angles (triangular, hexagonal, octagonal, or chamfered prisms).

5. **Reject axis-crossing profiles in `revolve()`:**
   - Before invoking `Manifold.revolve`, verify that all projected radial coordinates satisfy `min_r >= -1e-7` (clamping tiny negative floating-point noise `[-1e-7, 0]` to `0.0` so profiles touching the axis still succeed, while profiles crossing past `-1e-7` raise `ValueError("Profile must not cross the revolve axis")` -> `KernelError("INVALID_INPUT", "revolve", ...)`).

### `tests/test_kernel_manifold.py`
Add regression tests covering all five fixes:
- `make_face()` with a coplanar hole on an opposite-normal plane produces the expected holed volume after extrusion.
- `loft()` between squares on planes with rotated `x_dir` and opposite normals both validate and produce exact volume `160.0`.
- Boolean-trimmed cylinders (keyway-slotted shaft, union of two overlapping cylinders, cross-drilled cylinder) preserve `geom_type == "cylinder"` and accurate `radius`, while an extruded ellipse remains `"nurbs"`.
- `draft()` on all side faces of regular hexagonal and triangular prisms preserves planar side faces and matches exact analytical frustum volumes.
- `revolve()` with an axis-straddling profile raises `KernelError("INVALID_INPUT", "revolve", ...)`, while a profile touching the axis (`x = 0`) continues to succeed.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_kernel_manifold.py -v
uv run python -c "
import math
from cad.kernel import get_kernel
from cad.kernel.protocol import Circle2D, KernelError, Line2D, Plane, Spline2D

k = get_kernel('manifold')

# 1. Opposite-normal coplanar hole in make_face()
outer = k.make_wire([
    Line2D((0, 0), (10, 0)), Line2D((10, 0), (10, 10)),
    Line2D((10, 10), (0, 10)), Line2D((0, 10), (0, 0)),
], Plane.xy())
hole = k.make_wire([Circle2D((5, -5), 2)], Plane((0, 0, 0), (0, 0, -1), (1, 0, 0)))
plate = k.extrude(k.make_face(outer, [hole]), 5.0)
assert k.validate(plate).valid
assert abs(k.mass_properties(plate).volume - 5.0 * (100.0 - 4.0 * math.pi)) < 1.0

# 2. Loft across rotated x_dir and opposite-normal planes
sq = [
    Line2D((-2, -2), (2, -2)), Line2D((2, -2), (2, 2)),
    Line2D((2, 2), (-2, 2)), Line2D((-2, 2), (-2, -2)),
]
w0 = k.make_wire(sq, Plane.xy(0))
for p_top in (
    Plane((0, 0, 10), (0, 0, 1), (0, 1, 0)),
    Plane((0, 0, 10), (0, 0, -1), (1, 0, 0)),
):
    w1 = k.make_wire(sq, p_top)
    s = k.loft([w0, w1])
    assert k.validate(s).valid
    assert abs(k.mass_properties(s).volume - 160.0) < 1e-3

# 3. Boolean-trimmed cylinders retain cylinder classification & radius; ellipse does not
shaft = k.make_cylinder(5, 20, Plane.xy())
slot = k.make_box(10, 2, 20, Plane((2, -1, 0), (0, 0, 1), (1, 0, 0)))
keyed = k.boolean('cut', shaft, [slot])
keyed_cyls = [f for f in k.entities(keyed, 'face') if f.geom_type == 'cylinder']
assert len(keyed_cyls) == 1 and abs(keyed_cyls[0].radius - 5.0) < 0.02

c1 = k.make_cylinder(5, 10, Plane.xy())
c2 = k.make_cylinder(5, 10, Plane((6, 0, 0), (0, 0, 1), (1, 0, 0)))
merged = k.boolean('union', c1, [c2])
merged_cyls = [f for f in k.entities(merged, 'face') if f.geom_type == 'cylinder']
assert len(merged_cyls) == 2 and all(abs(f.radius - 5.0) < 0.02 for f in merged_cyls)

bore = k.make_cylinder(2, 20, Plane((-10, 0, 10), (1, 0, 0), (0, 1, 0)))
drilled = k.boolean('cut', shaft, [bore])
drilled_radii = sorted(f.radius for f in k.entities(drilled, 'face') if f.geom_type == 'cylinder')
assert len(drilled_radii) == 2
assert abs(drilled_radii[0] - 2.0) < 0.02 and abs(drilled_radii[1] - 5.0) < 0.02

ellipse_pts = [(5.0 * math.cos(t), 4.0 * math.sin(t)) for t in [i * math.tau / 32 for i in range(32)]]
ell_solid = k.extrude(k.make_face(k.make_wire([Spline2D(ellipse_pts, closed=True)], Plane.xy())), 10.0)
assert not any(f.geom_type == 'cylinder' for f in k.entities(ell_solid, 'face'))

# 4. Exact draft on non-orthogonal prisms (hexagonal & triangular)
for n_sides in (6, 3):
    pts = [(10.0 * math.cos(i * math.tau / n_sides), 10.0 * math.sin(i * math.tau / n_sides)) for i in range(n_sides)]
    w = k.make_wire([Line2D(pts[i], pts[(i + 1) % n_sides]) for i in range(n_sides)], Plane.xy())
    prism = k.extrude(k.make_face(w), 10.0)
    sides = [f.id for f in k.entities(prism, 'face') if abs(f.normal_or_axis[2]) < 0.5]
    drafted = k.draft(prism, sides, (0, 0, 1), math.atan(0.1), Plane.xy())
    assert k.validate(drafted).valid
    assert len(k.entities(drafted, 'face')) == n_sides + 2
    a0 = 10.0 * math.cos(math.pi / n_sides)
    a1 = a0 + 1.0
    area0 = n_sides * a0 * a0 * math.tan(math.pi / n_sides)
    area1 = n_sides * a1 * a1 * math.tan(math.pi / n_sides)
    expected = (10.0 / 3.0) * (area0 + area1 + math.sqrt(area0 * area1))
    assert abs(k.mass_properties(drafted).volume - expected) < 0.5

# 5. Revolve rejects axis-straddling profile
straddle = k.make_face(k.make_wire([
    Line2D((-2, 0), (5, 0)), Line2D((5, 0), (5, 6)),
    Line2D((5, 6), (-2, 6)), Line2D((-2, 6), (-2, 0)),
], Plane.xz()))
try:
    k.revolve(straddle, (0, 0, 0), (0, 0, 1), math.tau)
    raise AssertionError('Expected KernelError for axis-straddling revolve')
except KernelError as exc:
    assert exc.code == 'INVALID_INPUT' and exc.op == 'revolve'

k.close()
print('ALL F002 CHECKS PASSED')
"
uv run ruff check cad/kernel/manifold.py cad/kernel/adapters.py tests/test_kernel_manifold.py
```

## Out of Scope

- Do NOT modify `cad/kernel/protocol.py`, `cad/kernel/__init__.py`, `cad/kernel/occt.py`, or `cad/kernel/adapters.py`.
- Do NOT implement DSL, runtime, viewer, or evals.
