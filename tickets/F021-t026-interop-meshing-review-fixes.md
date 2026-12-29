# F021: Fix T026 Multi-Format Interop & Adaptive Meshing Review Findings

**Fixes:** T026 (`e087aff`)

Astra's post-commit correctness review reproduced 13 real bugs (3 High, 7 Medium, 3 Low) in T026. Every fix MUST include a focused regression test reproducing the exact probe below.

- Reviewed the ticket and `git show e087aff` across all 12 changed files.
- Executed focused `uv run python -c '...'` probes against an isolated archive of the exact commit using OCP 8.0.1.2.
- Ran the interop, STEP XCAF, and CLI test suites. **48 passed initially, and the remaining viewer test passed after installing its dependencies.**
- Ruff passed on all changed Python files.
- Verified the original working tree remains clean. No tracked files were modified.

The passing tests miss several defects described below.

### Shared reproduction setup

The Python snippets below use this common setup, executed in a disposable directory.

```python
from pathlib import Path
import math
import trimesh

from cad.dsl import *
from cad.kernel.occt import OcctKernel

k = OcctKernel()
I = mat4_identity()
b = k.make_box(10, 10, 10, Plane.xy())
P = {"a": (b, I), "b": (b, mat4_translate(30, 0, 0))}
```

---

## High severity

### H1. glTF sidecar bypasses source collision protection

**Files:** `cad/cli.py:387–401`, `cad/kernel/_occt_interop.py:923–939`

The CLI checks only the requested output path. OCCT's JSON glTF writer also writes a sibling `.bin` file.

**Reproduction** — in a disposable directory only:

```python
import subprocess

Path("model.py").write_text(
    "from cad.dsl import Part\nRESULT=Part.box(1,2,3)"
)
Path("alias.bin").symlink_to("model.py")

r = subprocess.run([
    "cad", "export", "model.py", "--output", "alias.gltf"
])
print(r.returncode, Path("model.py").read_bytes()[:20])
```

**Observed:** Exit code `0`. The model source was overwritten with binary geometry data.

A second confirmed case is `--format gltf --output same.bin`. The generated JSON references itself as its binary buffer. Reloading produced nonsensical bounding coordinates reaching approximately `1.35e37`.

**Expected:** Reject collisions involving every generated file before writing anything.

**Fix:** Determine the complete output set before invoking OCCT. Apply `_check_output_path` to both destinations, reject aliases between them, and stage the JSON and binary files before publishing them.

### H2. Multi-body BREP export silently fuses assembly components

**File:** `cad/runtime/_worker.py:409–417`

The worker performs a Boolean union to create a multi-part BREP. This changes topology and destroys component boundaries.

**Reproduction:**

```python
from cad.runtime.sandbox import export_model

Path("pair.py").write_text("""
from cad.dsl import *
p = Part.box(10,10,10)
RESULT = (Assembly().add("a", p)
          .add("b", p, mat4_translate(10,0,0)))
""")

print(export_model("pair.py", "pair.brep"))
print(k.validate(k.import_brep("pair.brep")))
```

**Observed:** Export reports `body_count: 2`. Re-import reports `solid_count=1`.

**Expected:** Two independently preserved solids, including their original touching faces.

**Fix:** Build a `TopoDS_Compound` containing the placed shapes using `BRep_Builder`. Write that compound without performing Boolean operations.

### H3. STL and surface-mode IGES imports turn enclosed cavities into solid material

**File:** `cad/kernel/_occt_interop.py:703–730, 814, 906`

The normalization helper converts every closed shell into an independent positive-volume solid. Inner shells defining voids consequently become additional material.

**Reproduction:**

```python
with build_context(k):
    p = Part.box(10,10,10).cut(
        Part.box(6,6,6).translate(2,2,2)
    )
    p.export_stl("void.stl")
    q = Part.import_stl("void.stl")
    print(p.mass_properties().volume)
    print(q.mass_properties().volume, q.validate())
```

**Observed:**

| Property | Original | Re-imported |
|---|---:|---:|
| Volume | 784 | 1216 |
| Solids | 1 | 2 |
| Valid | Yes | No |

The same result was reproduced using `IGESControl_Writer("MM", 0)` on the hollow box.

**Expected:** One valid hollow solid with volume `784`.

**Fix:** Classify shell containment and nesting before constructing solids. Attach correctly oriented inner shells to their enclosing outer shells. Preserve independent disconnected solids separately.

---

## Medium severity

### M1. AP242 silently loses distinct densities for identically named materials

**File:** `cad/kernel/_occt_interop.py:311–324, 388–450, 501–506`

**Reproduction:**

```python
k.export_step(P, "density.step", materials={
    "a": ("steel", 7.8),
    "b": ("steel", 8.0),
})
print(k.import_step_metadata("density.step"))
```

**Observed:** Both parts return density `7.8`. The raw STEP file contains only one material density representation, also `7.8`.

**Expected:** Densities `7.8` and `8.0` respectively, consistent with the ticket's `(name, density)` material identity.

**Fix:** Ensure distinct material specifications survive OCCT writer deduplication. If the writer cannot represent conflicting densities under one name, reject the conflict explicitly before export. Add a regression test using identical names and different densities.

### M2. Sphere STL fails the explicit watertightness and volume requirements

**Files:** `cad/kernel/_occt_interop.py:891–897`, `tests/test_interop_meshing.py:378–406`

**Reproduction:**

```python
s = k.make_sphere(10, (0,0,0))

for d in (0.5, 0.02):
    k.export_stl(
        {"sphere": (s, I)}, "sphere.stl",
        mesh_options=MeshOptions(linear_deflection=d),
    )
    m = trimesh.load("sphere.stl")
    print(d, m.is_watertight, len(m.faces),
          abs(m.volume / (4000 * math.pi / 3) - 1))
```

**Observed:**

| Linear deflection | Triangles | Watertight | Volume error |
|---:|---:|---|---:|
| 0.5 | 1,260 | No | 1.1635% |
| 0.02 | 5,008 | No | 0.2875% |

Both meshes contain two degenerate polar triangles.

The committed test changes the fine parameters to `0.01` and `0.06`, then removes degenerate triangles before checking watertightness. That masks both failures.

**Expected:** The exported mesh itself is watertight, and the specified fine sphere has volume error below `0.1%`.

**Fix:** Remove degenerate triangles during export and refine the curved-surface tessellation sufficiently to meet the acceptance threshold. Restore the ticket's exact test parameters and validate the unmodified exported file.

### M3. IGES import fails to sew trimmed surfaces stored as separate roots

**File:** `cad/kernel/_occt_interop.py:812–835`

**Reproduction:**

```python
from OCP.IGESControl import IGESControl_Writer

w = IGESControl_Writer("MM", 0)
for face in k._items(b, "face"):
    assert w.AddShape(face)
w.ComputeModel()
assert w.Write("faces.igs")

r = k.import_iges("faces.igs")
print([k.validate(s).solid_count for s in r.values()])
```

**Observed:** Six separate entries with solid counts `[0, 0, 0, 0, 0, 0]`.

I independently verified that normalizing the geometry reader's combined `OneShape()` produces one valid, closed solid from this same file.

**Expected:** One reconstructed box with volume `1000`.

**Fix:** Collect loose surface roots before sewing. Attempt connected-component reconstruction across roots when the CAF transfer yields surfaces without solids.

### M4. Assembly STL and glTF exports discard per-part mesh quality

**Files:** `cad/runtime/_worker.py:399–425`, `cad/dsl/assembly.py:403–435`

**Reproduction:**

```python
from cad.runtime.sandbox import export_model

Path("quality.py").write_text("""
from cad.dsl import *
p = Part.cylinder(10,20)
RESULT = (Assembly()
    .add("fine", p.with_mesh_quality(linear_deflection=.001))
    .add("coarse", p.with_mesh_quality(linear_deflection=.5),
         mat4_translate(30,0,0)))
""")

for ext in ("stl", "glb", "obj"):
    out = "quality." + ext
    export_model("quality.py", out)
    m = trimesh.load(out, force="mesh")
    x = m.triangles_center[:, 0]
    print(ext, sum(x < 15), sum(x > 15))
```

**Observed:**

| Format | Fine triangles | Coarse triangles |
|---|---:|---:|
| STL | 200 | 200 |
| GLB | 200 | 200 |
| OBJ | 1,256 | 200 |

Additionally, `BuildOptions(linear_deflection=.001)` on a single unannotated cylinder produced 200 triangles for STL and glTF, compared with 1,256 for OBJ.

**Expected:** Per-part settings and configured mesh defaults are honored consistently unless explicitly overridden.

**Fix:** Resolve effective mesh options per component. Mesh STL shapes individually before combining them, and include mesh quality in the glTF prototype cache key when instances request different quality.

### M5. Mixed open and closed STL geometry is silently discarded

**File:** `cad/kernel/_occt_interop.py:703–730, 906`

**Reproduction:**

```python
box = trimesh.creation.box()
triangle = trimesh.Trimesh(
    vertices=[[5,0,0], [5,0,1], [5,1,1]],
    faces=[[0,1,2]],
)
trimesh.util.concatenate([box, triangle]).export("mixed.stl")

s = k.import_stl("mixed.stl")
print(len(k._items(s, "face")))
```

**Observed:** The 13-triangle input becomes a 12-face shape. The disconnected triangle disappears without an error.

**Expected:** Preserve all imported geometry or explicitly reject unsupported mixed geometry.

**Fix:** Retain unconsumed faces and open shells when constructing the resulting compound, or raise an informative `IO_ERROR` when lossless normalization is impossible.

### M6. Manifold STEP silently ignores the requested schema

**File:** `cad/kernel/manifold.py:1811–1823, 2145`

**Reproduction:**

```python
from cad.kernel.manifold import ManifoldKernel

f = ManifoldKernel()
parts = {"a": (f.make_box(1,1,1,Plane.xy()), I)}

for schema in ("AP242DIS", "AP203"):
    f.export_step(parts, "mf.step", schema=schema)
    print(schema, [
        l for l in Path("mf.step").read_text().splitlines()
        if "FILE_SCHEMA" in l
    ])
```

**Observed:** Both requests yield `FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));`. The equivalent CLI request using `--kernel manifold --schema AP203` exits successfully.

**Expected:** A file conforming to the requested schema or an explicit unsupported-operation error.

**Fix:** Implement schema-aware serialization or reject unsupported explicit schema selections. Preserve the legacy Manifold default workflow. Avoid silently advertising compliance with a schema the writer cannot produce.

### M7. The new sandbox export API can overwrite its own source

**File:** `cad/runtime/sandbox.py:320–343`

**Reproduction** — in a disposable directory only:

```python
from cad.runtime.sandbox import export_model

p = Path("source.py")
p.write_text("from cad.dsl import Part\nRESULT=Part.box(1,2,3)")
print(export_model(p, p, fmt="stl"))
print(p.read_bytes()[:30])
```

**Observed:** Returns `ok=True`. The model source becomes an STL file beginning with `STL Exported by Open CASCADE`.

**Expected:** The unified programmatic export entry point rejects source/output collisions just as the CLI does.

**Fix:** Move collision validation into a shared utility called by `export_model()` before dispatch, including path aliases and secondary output files.

---

## Low severity

### L1. Manifold STL import selects the parser from the filename

**File:** `cad/kernel/manifold.py:1889–1896`

**Reproduction:**

```python
from cad.kernel.manifold import ManifoldKernel

f = ManifoldKernel()
parts = {"a": (f.make_box(1,1,1,Plane.xy()), I)}
f.export_stl(parts, "mesh.dat")
f.import_stl("mesh.dat")
```

**Observed:** `IO_ERROR: file_type 'dat' not supported` for a valid STL written by the same kernel. Conversely, passing a valid OBJ file to `import_stl()` succeeds.

**Expected:** The STL-specific API reads STL content independently of the extension and rejects other formats.

**Fix:** Pass `file_type="stl"` explicitly to `trimesh.load()`.

### L2. Manifold STL export accepts invalid mesh parameters

**File:** `cad/kernel/manifold.py:1874–1878`

**Reproduction:**

```python
from cad.kernel.manifold import ManifoldKernel

f = ManifoldKernel()
parts = {"a": (f.make_box(1,1,1,Plane.xy()), I)}
f.export_stl(
    parts, "invalid.stl",
    mesh_options=MeshOptions(linear_deflection=-1),
)
```

**Observed:** Export succeeds. The equivalent CLI command with `--kernel manifold --linear-deflection -1` exits `0`. OCCT rejects the same input, as does Manifold's own `tessellate()`.

**Expected:** Consistent rejection of invalid numeric mesh options.

**Fix:** Share mesh-option validation between tessellation and STL export before discarding controls that have no effect on an existing mesh.

### L3. The ticket's acceptance command cannot collect the new test suite

**File:** `tests/test_interop_meshing.py:1`

**Reproduction:**

```bash
uv run pytest tests/test_interop_and_meshing.py \
  tests/test_step_xcaf.py tests/test_cli_e2e.py -v
```

**Observed:** `ERROR: file or directory not found: tests/test_interop_and_meshing.py`. Zero tests collected.

**Expected:** The exact acceptance command runs successfully.

**Fix:** Rename the committed test file to `tests/test_interop_and_meshing.py`, as specified by T026.

---

## Requirements verified without additional findings

- Standard AP242 round-trip with distinct material names, RGB colors, nested groups, and placements.
- OCCT AP214CD and AP203 schema selection.
- Ordinary solid IGES round-trip and single-root surface sewing.
- Single-shape BREP preservation.
- Binary and ASCII STL selection.
- Native GLB/glTF geometry, assembly placement, and distinct instance colors.
- OBJ geometry, component names, placements, and per-part tessellation.
- Adaptive remeshing, kernel capability flags, adapter forwarding, and Manifold unsupported-operation responses.
- Existing `cad export-step` compatibility tests and primary CLI output collision checks.

The concrete ticket interfaces specify export-only support for glTF/GLB and OBJ. I therefore did not classify missing import methods for those formats as defects.

**Recommendation:** Block acceptance until H1–H3 are fixed. Restore the ticket's original sphere assertions and add regression coverage for the confirmed metadata, assembly, and import failures before closing T026.

## Acceptance Criteria

- All 13 findings (H1–H3, M1–M7, L1–L3) fixed cleanly with regression tests.
- Rename `tests/test_interop_meshing.py` to `tests/test_interop_and_meshing.py` (L3).
- `uv run pytest tests/test_interop_and_meshing.py tests/test_step_xcaf.py tests/test_cli_e2e.py -v` passes 100%.
- `uv run ruff check cad tests` passes cleanly.
