# F020: Fix Wave 6–7 Review Findings (T022, T023, T024, T025)

**Fixes:** T022 (`5f9ee74`), T023 (`4f02e82`), T024 (`b3e2cde`), T025 (`24f3aa1`)

Astra's post-commit correctness review reproduced 16 real bugs (6 High, 9 Medium, 1 Low) across T022–T025. Every fix MUST include a focused regression test reproducing the exact probe below.

# Correctness review of T022–T025

Reviewed the four git show diffs against their tickets and reproduced the findings on main at 24f3aa1. Line numbers refer to that checkout. The review used focused Python probes, without running the full test suite.

**16 findings · 6 High · 9 Medium · 1 Low**

| Ticket | Commit | High | Medium | Low |
|---|---|---:|---:|---:|
| T022 | 5f9ee74 | 2 | 1 | 0 |
| T023 | 4f02e82 | 3 | 2 | 0 |
| T024 | b3e2cde | 0 | 3 | 1 |
| T025 | 24f3aa1 | 1 | 3 | 0 |

Prioritize the six High findings. Each returns an incorrect sheet, solid or profile without signaling failure.

## Reproduction

From `/workspace/cad-agent`, run `uv run python -c '…'` with the following setup followed by any one numbered snippet inside the same quoted command. The helpers mock DXF file I/O so the real writer and reader can run without creating drawings. The spherical shell probe ends with the expected exception.

```python
from cad.dsl import *
from cad.kernel.occt import OcctKernel
k=OcctKernel()
ctx=build_context(k)
ctx.__enter__()
from unittest.mock import patch
def read(p):
 with patch("pathlib.Path.write_text") as w:
  p.export_dxf("/tmp/x.dxf",include_hidden=False)
 data=w.call_args.args[0]
 with patch("pathlib.Path.is_file",return_value=True),patch("pathlib.Path.read_text",return_value=data):
  return Sketch.from_dxf("/tmp/x.dxf")
def circle(units,z):
    data=f"0 SECTION 2 HEADER 9 $INSUNITS 70 {units} 0 ENDSEC 0 SECTION 2 ENTITIES 0 CIRCLE 8 0 10 2 20 0 40 1 210 0 220 0 230 {z} 0 ENDSEC 0 EOF".replace(" ","\n")+"\n"
    with patch("pathlib.Path.is_file",return_value=True),patch("pathlib.Path.read_text",return_value=data):
        return Sketch.from_dxf("test.dxf")
```

## T022 · Surfaces and sewing

### 1. High — Ruled sheets silently lose rail segments

`cad/kernel/_occt_surfaces.py:557–567`

Returns 75 mm² for parallel 10 mm rails spaced 10 mm apart. Shell_s pairs only the first segment of the lower rail with the upper rail, producing a trapezoid. The full sheet is 100 mm².

```python
a=Wire3D().move_to(0,0,0).line_to(5,0,0).line_to(10,0,0)
b=Wire3D().move_to(0,0,10).line_to(10,0,10)
print(Surface.ruled(a,b).area())
```

**Suggested fix** — Match subdivisions along both rails before calling Shell_s, or reject mismatched edge counts. Verify that both complete rails bound the result.

### 2. High — Sewing returns a self-intersecting solid

`cad/kernel/_occt_surfaces.py:676–708`

Returns 784 mm³ and validate() reports self-intersection. The smaller shell extends to x=6 beyond the outer x=5 wall, yet its entire volume is subtracted. Positive mass and BRepCheck alone miss the crossing. T022 requires the returned Part to pass validate().

```python
def cube(d):
    a=Surface.planar(Sketch().rect(d,d))
    return [a,a.translate(0,0,d),Surface.extrude(Sketch().rect(d,d),(0,0,1),d)]
p=Surface.sew_to_solid(cube(10)+[s.translate(3,1,2) for s in cube(6)])
print(p.mass_properties().volume,p.validate())
```

**Suggested fix** — Check shell intersections and nesting, and run the same self-intersection checks as OcctKernel.validate before returning. Raise NON_MANIFOLD for crossing shells.

### 3. Medium — Sewing rejects an already closed spherical shell

`cad/kernel/_occt_surfaces.py:636–650`

The input shell is closed and makes a valid solid directly. Sewing reduces it to a FACE. The shell lookup then raises NON_MANIFOLD claiming free edges.

```python
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
s=Surface.revolve(Wire3D().move_to(0,0,-5).arc_to((5,0,0),(0,0,5)),(0,0,0),(0,0,1))
sh=TopoDS.Shell(k._shapes[s.shape_id])
print(BRep_Tool.IsClosed_s(sh),k._shapes[Surface.sew([s]).shape_id].ShapeType())
print(Part(k._store(BRepBuilderAPI_MakeSolid(sh).Solid())).validate())
Surface.sew_to_solid([s])
```

**Suggested fix** — Preserve an already closed single shell or rebuild a shell around a standalone closed face, then run the standard closure and solid checks.

## T023 · Projection, wrapping, healing and defeaturing

### 4. High — Healing turns a cavity into overlapping material

`cad/kernel/_occt_bop.py:854–858,898–921`

A valid 936 mm³ hollow box becomes two overlapping solids totaling 1064 mm³. Sewing loses the shell hierarchy, then SolidFromShell makes the 64 mm³ cavity a positive solid.

```python
p=Part.box(10,10,10).cut(Part.box(4,4,4).translate(3,3,3))
for q in (p,p.heal(sew=True)):
    print(q.mass_properties().volume,q.validate())
```

**Suggested fix** — Reconstruct containment before solidification. Attach inner shells to their enclosing solid with void orientation, keep independent outer shells separate and validate the result.

### 5. High — Cylindrical wrapping deforms splines

`cad/kernel/_occt_bop.py:670–722`

Planar area is 14.3999 mm². Wrapped areas are 19.4161, 20.5262 and 20.8754 mm². The ticket mapping u=x/R, v=y preserves area because the cylinder area element is R du dv. Refitting after scaling x changes the spline parametrization and shape.

```python
s=Sketch().spline([(0,0),(1,2),(4,3),(6,0)]).close()
print(Surface.planar(s).area())
for r in (5,10,20):
    print(Part.wrap_cylinder(s,r).mass_properties().surface_area)
```

**Suggested fix** — Fit the original sketch spline with the same algorithm as the planar wire, then scale the x coordinates of the B-spline poles by 1/R while retaining knots, multiplicities and weights.

### 6. High — Wrap and emboss discard holes

`cad/dsl/part.py:383–388,514–517`

Both tools measure 67.19997 mm³. The perforated tool should measure (64−16) × (11²−10²)/20 = 50.4 mm³. Only sketch._curves reaches the kernel. Emboss and deboss consume this same filled tool.

```python
for s in (Sketch().rect(8,8),Sketch().rect(8,8).rect_hole(4,4)):
    print(Part.wrap_cylinder(s,10,depth=1).mass_properties().volume)
```

**Suggested fix** — Map inner loops to the cylinder and add them as holes before thickening. Reject sketches with holes explicitly until that is supported.

### 7. Medium — Closest normal projection imprints the opposite face too

`cad/kernel/_occt_bop.py:508–519,536–548`

Reports two wires and splits both faces into two. Every point is 2 mm from the top and 12 mm from the bottom. T023 specifies closest normal projection when direction is omitted. Directional projection explicitly allows multiple hits.

```python
p=Part.box(10,10,10)
s=Sketch(Plane.xy(12)).circle(2,(5,5))
print(len(k.project_wire(s.to_wire(),p.shape_id)))
q=p.imprint(s)
print(len(q.faces().top()),len(q.faces().bottom()))
```

**Suggested fix** — Filter normal projection branches by source parameter and minimum distance before assembling wires. Keep directional behavior unchanged.

### 8. Medium — Defeature reports success when no selected face was removed

`cad/kernel/_occt_bop.py:948–958`

Both comparisons are True. Removing a whole box lid cannot restore a closed solid from the remaining planes. OCCT finishes with the original shape and the API silently returns it as the defeatured result.

```python
p=Part.box(10,10,10)
q=p.defeature(p.faces().top())
print(q.shape_id==p.shape_id,q.faces().top().ids()==p.faces().top().ids())
```

**Suggested fix** — Check removal history and surviving selected faces in addition to IsDone. Surface a KernelError when the requested removal fails, including partial failures.

## T024 · Geometric queries

### 9. Medium — Principal inertia accepts open sheets

`cad/kernel/_occt_queries.py:116–124`

The default zero depth produces a face with no solids. The query returns moments near (151.49, 81.95, 71.51) mm⁵. An open surface can have a positive signed volume integral, which passes the guard despite having no enclosed mass.

```python
p=Part.wrap_cylinder(Sketch().rect(8,8),10)
print(len(p.solids()),p.principal_inertia().moments)
```

**Suggested fix** — Require closed solid topology before volume integration and reject sheet inputs with INVALID_INPUT.

### 10. Medium — Translation can produce negative principal moments

`cad/kernel/_occt_queries.py:117–128`

The moments change from (650000, 500000, 250000) to approximately (2371672, 356387, −2728058) mm⁵. Centroidal moments must be translation invariant. The large world offset causes cancellation.

```python
p=Part.box(10,20,30)
for q in (p,p.translate(1e9,1e9,1e9)):
    print(q.principal_inertia().moments)
```

**Suggested fix** — Translate a temporary shape near the origin before integrating. Translation preserves the axes. Reject materially negative moments. Changing only the GProp_GProps constructor reference point did not fix this probe.

### 11. Medium — Face evaluation returns a point inside a through-hole

`cad/kernel/_occt_queries.py:225–235`

The default result (5,5,10) is 2 mm from the nearest material. The ticket’s linear UV bounds mapping is implemented, but the returned normal and curvature describe the untrimmed plane at a location outside the selected face.

```python
p=Part.box(10,10,10).cut(Part.cylinder(2,10).translate(5,5,0))
e=p.eval_face(p.faces().top())
print(e.point,p.closest_point(e.point).distance)
```

**Suggested fix** — Preserve the specified UV mapping and classify the mapped UV against the trimmed face. Raise a clear domain error outside the face.

### 12. Low — Tangent traversal excludes exact right angles at the inclusive limit

`cad/kernel/_occt_queries.py:448,480–485`

Returns 1 then 12. The first tolerance includes the 90° joints, but cos(π/2) evaluates slightly above the exact zero dot product.

```python
p=Part.box(10,10,10)
for a in (90,90.0001):
    print(len(p.tangent_edges(p.edges().first(),angle_tol_deg=a)))
```

**Suggested fix** — Use a small floating-point allowance in the inclusive cosine comparison or compare angles with a stable atan2 formulation.

## T025 · DXF import and round trips

### 13. High — DXF round trip silently fills a valid near-rim hole

`cad/dsl/drawing.py:830–845,1039–1042`

Volume increases from 31412.78494 to 31415.92654 mm³, exactly one hole volume. Both circles are in the export. The bore fits completely, but its first sampled point lies outside the inscribed 64-gon used for the outer circle.

```python
p=Part.cylinder(100,1).cut(Part.cylinder(1,1).translate(98.8,4.9,0))
print(p.mass_properties().volume,read(p).extrude(1).mass_properties().volume)
```

**Suggested fix** — Use analytic containment for circles and arcs or a tolerance-controlled classifier for the actual loops. Never silently discard an unclassified loop.

### 14. Medium — DXF import drops disconnected profiles

`cad/dsl/drawing.py:1030–1047`

The two visible circles become one disk. Volume falls from 106.81415 to 78.53982 mm³. The reader keeps the largest outer loop and ignores disconnected loops. It likewise chooses only the longest open chain when no closed loop exists.

```python
p=Part.cylinder(5,1).union(Part.cylinder(3,1).translate(15,0,0))
print(p.mass_properties().volume,read(p).extrude(1).mass_properties().volume)
```

**Suggested fix** — Preserve all components if supported. Otherwise reject multiple outer profiles or unconsumed chains with an actionable error instead of returning an incomplete sketch.

### 15. Medium — DXF import ignores explicit inch units

`cad/dsl/drawing.py:887–888,928–999`

An inch file ($INSUNITS=1) with center (2,0) and radius 1 imports at (2,0) mm with radius 1 mm. Expected (50.8,0) mm and radius 25.4 mm. The header is skipped.

```python
print(circle(1,1)._curves)
```

**Suggested fix** — Read the declared units and convert all lengths to millimeters. Reject unsupported explicit units.

### 16. Medium — DXF import mirrors circles with a negative extrusion normal

`cad/dsl/drawing.py:938–948`

A millimeter circle with extrusion (0,0,−1) and object coordinates (2,0) imports at (+2,0). Its world center is (−2,0) because the object X axis is reversed.

```python
print(circle(4,-1)._curves)
```

**Suggested fix** — Transform object coordinates into the drawing plane before building curves. Handle reversed arc and bulge orientation and reject unsupported nonplanar entities.



## Acceptance Criteria

- All 16 findings fixed cleanly with regression tests in the corresponding test modules (`tests/test_freeform_surfaces.py`, `tests/test_bop_healing_projection.py`, `tests/test_geometric_queries.py`, `tests/test_hlr_drawings.py`).
- `uv run pytest tests/test_freeform_surfaces.py tests/test_bop_healing_projection.py tests/test_geometric_queries.py tests/test_hlr_drawings.py -v` passes 100%.
- `uv run ruff check cad tests` passes cleanly.
