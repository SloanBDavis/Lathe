# Agent-Native CAD Architecture

## 1. Core Thesis & Non-Goals

Traditional CAD apps—and our prior attempt in `reference/partbench` (~294k LOC TypeScript, ~32k lines of docs, 28/339 parity features done)—invert the problem for agents: they invent a massive custom document/command AST (`CADOps`), compile a C++ kernel to 32-bit single-threaded WASM inside a browser, and chase a 339-feature desktop UI checklist. In `partbench`, changing a gearbox ratio from 2:1 to 3:1 required **1,763 JSON operations**.

In an agent-native CAD system, **Python code is the parametric model**:

1. **Single source of truth:** A git-versioned `model.py` script *is* the feature tree, parameter table, and assembly definition. Changing a gearbox from 2:1 to 3:1 is a 1-line diff (`output_teeth = 60`). Undo, branching, diffing, and review come free from Git.
2. **Swappable native kernel:** We never own B-Rep math. All geometry runs natively (64-bit, multi-threaded) behind a thin, kernel-agnostic Python `Kernel` protocol—starting on **OCCT**, with **NVIDIA USD BRep (SMLib)** and **next.BREP.io (`BREP_kernel` via PyO3)** droppable in later.
3. **Closed verification loop:** Agents don't eyeball blindly; every edit triggers a fast, deterministic build pipeline returning hard engineering signals (validity, dimensions, mass properties, clearances/interferences, parameter-sweep stability, and multi-view renders).
4. **Thin human surface:** A local browser viewer, click-a-face-to-edit, and a live parameter panel. No sketcher UI, no feature-tree editor, no 2D drafting sheets, no custom file format, and no pro-CAD parity checklist.
5. **Evals decide what "better" means:** A curated corpus of real mechanical parts and revision tasks gates every DSL, agent-loop, and kernel decision.

---

## 2. System Components & Boundaries

Five lean components with strict one-way dependencies (target <10k LOC total before optional second kernels):

```text
                       Git repo: model.py (+ optional params.json)
                                         │
          ┌──────────────────────────────┼──────────────────────────────┐
          ▼                              ▼                              ▼
   [4. Agent Loop]               [5. Thin Viewer]               [6. Eval Harness]
   Edit / CLI / MCP              Browser UI + Local WS          Corpus + Scorecard
          │                       (view, pick, params)                  │
          └──────────────┬───────────────┴──────────────┬───────────────┘
                         ▼                              ▼
                 [3. Build & Verification Runtime]  (subprocess sandbox)
                 Executes model.py → validity, mass, clearance, renders
                         │
                         ▼
                 [1. Python Modeling DSL]  (fluent API, Param, selectors, provenance)
                         │
                         ▼
                 [2. Kernel Interface]  (opaque handles, pure B-Rep ops, pick maps)
                   ├── OcctKernel        (Phase 1: native OCP)
                   ├── SmlibKernel       (Phase 4: NVIDIA USD BRep / SmApiBrep)
                   └── RustBrepKernel    (Phase 4: next.BREP.io via PyO3)
```

| Component | Owns | Explicitly Does NOT Own | Target Size |
| :--- | :--- | :--- | :--- |
| **1. Modeling DSL (`cad/dsl/`)** | Fluent `build123d`-style Python API (`Sketch`, `Part`, `Assembly`, `Param`), geometric entity selectors (`.faces().top()`, `.edges(Z)`), source-line provenance tagging. | Direct kernel calls (talks only to `Kernel`), UI state, agent prompts. | ~1.5k LOC |
| **2. Kernel Layer (`cad/kernel/`)** | `Kernel` protocol, backend adapters (`occt`, `smlib`, `rust_brep`), opaque handle arena, normalized `KernelError`, tessellation + `PickMap`, STEP I/O. | Feature history, parameters, selectors, caching, rendering, UI. | ~0.4k protocol + ~1.5k/backend |
| **3. Build & Verify Runtime (`cad/runtime/`)** | Isolated subprocess execution (timeout/memory limits), content-hash build cache, B-Rep/mass/interference checks, parameter-sweep checks, headless multi-view PNG renderer. | Editing `model.py`, LLM orchestration, browser state. | ~1.5k LOC |
| **4. Agent Loop (`cad/agent/`)** | Edit → build → verify → inspect → visual check → fix loop; thin MCP server exposing the same tools to external agents; git rollback/diff guard. | Geometry math, custom CAD command protocols. | ~1.0k LOC |
| **5. Thin Human Surface (`viewer/`)** | Local HTTP/WS server + Three.js viewer: orbit/section/measure, click face/edge → `SelectionContext` + prompt box, auto-rendered `PARAMS` panel. | Geometry kernel, WASM, OPFS, sketch editing, document transactions. | ~2.0k LOC |
| **6. Eval Harness (`evals/`)** | Real-part corpus, declarative grading specs, runner over `(agent, llm, kernel)` matrices, scorecard & regression diffing. | Production runtime dependencies. | ~0.8k LOC |

### Boundary Invariants

- **Scripts never import a concrete kernel.** `model.py` imports only `cad.dsl`. Swapping OCCT for SMLib or `BREP_kernel` is a runtime flag (`--kernel=smlib`), never a script rewrite.
- **All build artifacts are derived and disposable.** `.glb`, `.step`, `pick_map.json`, `views/*.png`, and `build_report.json` live in a gitignored `.cad-cache/<content-hash>/` directory.
- **No CADOps command protocol.** The agent edits Python directly using standard file/patch tools and invokes a small set of read/build/inspect tools.

---

## 3. The Kernel Interface (Concrete API)

To keep OCCT, NVIDIA USD BRep (SMLib), and next.BREP.io cleanly swappable, the boundary uses **opaque integer handles** (scoped to a single build `Kernel` context), **immutable value descriptors**, **millimeters + Z-up + radians**, and **normalized errors**. High-level selectors (`.faces().largest()`, `.edges().parallel_to(Z)`) live *above* the kernel in `cad/dsl/` using `entities()`—so they are written once, not per backend.

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Mapping, NewType, Protocol, Sequence
import numpy as np

ShapeId = NewType("ShapeId", int)   # Solid, Shell, or Compound
FaceId  = NewType("FaceId", int)
EdgeId  = NewType("EdgeId", int)
WireId  = NewType("WireId", int)

Vec3 = tuple[float, float, float]
Mat4 = tuple[float, ...]  # 16-element row-major rigid transform (mm)

@dataclass(frozen=True)
class Plane:
    origin: Vec3
    normal: Vec3
    x_dir: Vec3

# --- 2D curve segments (in Plane local 2D coords, mm) ---
@dataclass(frozen=True)
class Line2D:    start: tuple[float, float]; end: tuple[float, float]
@dataclass(frozen=True)
class Arc2D:     start: tuple[float, float]; mid: tuple[float, float]; end: tuple[float, float]
@dataclass(frozen=True)
class Circle2D:  center: tuple[float, float]; radius: float
@dataclass(frozen=True)
class Spline2D:  points: Sequence[tuple[float, float]]; closed: bool = False
Curve2D = Line2D | Arc2D | Circle2D | Spline2D

# --- Normalized descriptors & results ---
@dataclass(frozen=True)
class BBox:
    min_pt: Vec3
    max_pt: Vec3

@dataclass(frozen=True)
class EntityDescriptor:
    id: int
    kind: Literal["solid", "face", "edge", "vertex"]
    geom_type: Literal["plane", "cylinder", "cone", "sphere", "torus", "nurbs",
                       "line", "circle", "ellipse", "bspline", "point", "solid"]
    bbox: BBox
    centroid: Vec3
    area_or_length: float
    normal_or_axis: Vec3 | None = None
    radius: float | None = None
    signature: str = ""  # stable geometric hash (quantized type + centroid + normal + measure)

@dataclass(frozen=True)
class MassProperties:
    volume: float          # mm^3
    surface_area: float    # mm^2
    center_of_mass: Vec3   # mm
    inertia_tensor: tuple[tuple[float, float, float], ...]  # unit density

@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    is_closed_manifold: bool
    solid_count: int
    issues: tuple[str, ...]

@dataclass(frozen=True)
class DistanceResult:
    distance: float
    point_a: Vec3
    point_b: Vec3

@dataclass(frozen=True)
class Interference:
    part_a: str
    part_b: str
    overlap_volume: float   # > 0 => collision
    min_distance: float     # 0 if touching/colliding

@dataclass(frozen=True)
class Tessellation:
    positions: np.ndarray            # float32 (N, 3)
    normals: np.ndarray              # float32 (N, 3)
    indices: np.ndarray              # uint32  (T, 3)
    edge_positions: np.ndarray       # float32 (E, 3) line-list pairs
    face_tri_ranges: np.ndarray      # uint32  (F, 2) [start_tri, tri_count]
    edge_seg_ranges: np.ndarray      # uint32  (K, 2) [start_seg, seg_count]
    faces: tuple[EntityDescriptor, ...]
    edges: tuple[EntityDescriptor, ...]

@dataclass(frozen=True)
class KernelCapabilities:
    name: str
    version: str
    variable_fillet: bool
    draft: bool
    loft_with_guides: bool
    op_history: bool          # supports modified/generated face tracking
    step_assembly_io: bool
    usd_brep_native: bool

class KernelError(Exception):
    def __init__(self, code: Literal[
        "INVALID_INPUT", "NON_MANIFOLD", "BOOLEAN_FAILED", "FILLET_FAILED",
        "SHELL_FAILED", "UNSUPPORTED_OP", "IO_ERROR"
    ], op: str, message: str, entity_ids: Sequence[int] = ()):
        super().__init__(f"[{code}] {op}: {message}")
        self.code, self.op, self.entity_ids = code, op, tuple(entity_ids)


class Kernel(Protocol):
    """Thin, stateless-handle B-Rep kernel boundary. One instance per build."""
    def capabilities(self) -> KernelCapabilities: ...
    def close(self) -> None: ...  # frees native arena

    # 1. 2D Construction
    def make_wire(self, curves: Sequence[Curve2D], plane: Plane) -> WireId: ...
    def make_face(self, outer: WireId, holes: Sequence[WireId] = ()) -> FaceId: ...

    # 2. 3D Primitives & Feature Generation
    def make_box(self, dx: float, dy: float, dz: float, plane: Plane) -> ShapeId: ...
    def make_cylinder(self, radius: float, height: float, plane: Plane) -> ShapeId: ...
    def make_cone(self, r1: float, r2: float, height: float, plane: Plane) -> ShapeId: ...
    def make_sphere(self, radius: float, center: Vec3) -> ShapeId: ...
    def extrude(self, face: FaceId, distance: float, symmetric: bool = False) -> ShapeId: ...
    def revolve(self, face: FaceId, axis_origin: Vec3, axis_dir: Vec3, angle_rad: float) -> ShapeId: ...
    def sweep(self, profile: FaceId, path: WireId) -> ShapeId: ...
    def loft(self, profiles: Sequence[WireId | FaceId], ruled: bool = False) -> ShapeId: ...

    # 3. Booleans, Local Modifiers & Transforms
    def boolean(self, op: Literal["union", "cut", "intersect"],
                target: ShapeId, tools: Sequence[ShapeId]) -> ShapeId: ...
    def fillet(self, shape: ShapeId, edges: Sequence[EdgeId], radius: float) -> ShapeId: ...
    def chamfer(self, shape: ShapeId, edges: Sequence[EdgeId], d1: float, d2: float | None = None) -> ShapeId: ...
    def shell(self, shape: ShapeId, open_faces: Sequence[FaceId], thickness: float) -> ShapeId: ...
    def draft(self, shape: ShapeId, faces: Sequence[FaceId],
              pull_dir: Vec3, angle_rad: float, neutral_plane: Plane) -> ShapeId: ...
    def transform(self, shape: ShapeId, matrix: Mat4) -> ShapeId: ...
    def mirror(self, shape: ShapeId, plane: Plane) -> ShapeId: ...

    # 4. Topology & Engineering Queries
    def entities(self, shape: ShapeId,
                 kind: Literal["solid", "face", "edge", "vertex"]) -> list[EntityDescriptor]: ...
    def validate(self, shape: ShapeId) -> ValidationResult: ...
    def bounding_box(self, shape: ShapeId) -> BBox: ...
    def mass_properties(self, shape: ShapeId) -> MassProperties: ...
    def min_distance(self, a: ShapeId, b: ShapeId) -> DistanceResult: ...
    def interference(self, parts: Mapping[str, ShapeId],
                     clearance_tol: float = 0.0) -> list[Interference]: ...

    # 5. Tessellation (for viewer + headless renderer) & Exchange
    def tessellate(self, shape: ShapeId,
                   linear_deflection: float = 0.05,
                   angular_deflection: float = 0.25) -> Tessellation: ...
    def import_step(self, path: str) -> dict[str, ShapeId]: ...
    def export_step(self, parts: Mapping[str, tuple[ShapeId, Mat4]], path: str) -> None: ...

    # 6. Optional provenance hook (returns {new_face_id: source_face_ids} if op_history=True)
    def last_face_history(self) -> Mapping[FaceId, tuple[FaceId, ...]] | None: ...
```

### Target Kernel Mapping

| Capability | OCCT (`OcctKernel`, Phase 1) | NVIDIA USD BRep (`SmlibKernel`, Phase 4) | next.BREP.io (`RustBrepKernel`, Phase 4) |
| :--- | :--- | :--- | :--- |
| **Binding** | Native Python `OCP` wheels (C++ OCCT 7.8+) | Official Python bindings over `SmApiBrep` (Apache 2.0) | Thin `PyO3` / `maturin` Python module over `BREP_*` crates |
| **B-Rep core** | `BRepPrimAPI`, `BRepAlgoAPI`, `BRepFilletAPI`, `BRepOffsetAPI` | `SmApiBrep` primitives, booleans, fillets, shells, sweeps, skins | `BREP_construction`, `BREP_boolean`, `BREP_blend`, `BREP_offset` |
| **Queries** | `BRepCheck_Analyzer`, `BRepGProp`, `BRepExtrema_DistShapeShape` | SMLib manifold validator, mass props, closest-point | `BREP_topology` validation, mass props, `BREP_geometry` distance |
| **Tessellation** | `BRepMesh_IncrementalMesh` per-face triangle ranges | Built-in SMLib / USD BRep tessellator | `BREP_topology` tessellator |
| **Exchange** | XCAF `STEPCAFControl_Reader/Writer` (AP214/AP242) | Native OpenUSD `PrelimBrep` + built-in OCCT/STEP converters | Native `BREP_*` STEP / IGES / GLB |

### Provenance & Face-Picking Across Kernels

When a user clicks a face in the viewer, the agent needs to know *which line of `model.py`* created it—not just an opaque integer.
- Every DSL call captures `(feature_name, file, line)` via `inspect.currentframe()` (or explicit `with feature("flange"):` tags) and attaches it to newly produced `FaceId`s using `last_face_history()` where supported, falling back to geometric signature diffing (`EntityDescriptor.signature` before vs. after each op) on kernels without history tracking.
- Clicking a face sends a compact `SelectionContext` to the agent: `{body, face_signature, geom_type, radius, area, centroid, normal_or_axis, hit_point, provenance: "model.py:42 (flange)"}`.

---

## 4. Agent Loop & Verification Signals

Every iteration is **edit → build → tiered verification → diagnose/fix**, ordered from cheapest deterministic checks to expensive visual checks. Expensive stages never run on broken geometry.

```text
  [Prompt / Spec / Face Pick]
               │
               ▼
       ┌─► Edit model.py (standard file/patch edit)
       │       │
       │       ▼
       │   Stage 0: Sandboxed Subprocess Build (timeout, mem cap)
       │       ├─ Fail → exact Python traceback / KernelError(code, op, line) ──┐
       │       ▼                                                               │
       │   Stage 1: Topology & Validity (manifold, closed, solid count)        │
       │       ├─ Fail → non-manifold / split-solid diagnostic ────────────────┤
       │       ▼                                                               │
       │   Stage 2: Engineering Measurements & Invariants                      │
       │       • BBox, mass props, inertia                                     │
       │       • Pairwise assembly interference (overlap vol) & clearances     │
       │       • Script expect_*() assertions + spec tolerances                │
       │       • Parametric sweep: rebuild at PARAMS min/max bounds            │
       │       ├─ Fail → exact numeric deltas (actual vs expected) ────────────┤
       │       ▼                                                               │
       │   Stage 3: Multi-View Render & Visual Critic                          │
       │       • Deterministic 6-view contact sheet (iso×2, front, top, right, │
       │         section/exploded) with crease edges, axes, bbox dimensions    │
       │       • VLM compares sheet (+ prior diff sheet) against intent        │
       │       ├─ Defect → structured critique + optional zoom/section render ─┤
       │       ▼                                                               │
       │   PASS → update viewer via WS, record BuildReport, git checkpoint     │
       └─────────────────────────────────── (retry up to budget N, else ask) ◄─┘
```

### Verification Signal Details

| Stage | Signal | Typical Latency | Catches |
| :--- | :--- | :--- | :--- |
| **0. Build** | Exit status, Python exception + line, `KernelError(code, op, entity_ids)` | 50–400 ms | Syntax errors, bad selectors (empty edge set), failed fillets/booleans. |
| **1. Validity** | `validate()` per body: closed manifold, no self-intersections, expected solid count | 10–50 ms | Open shells, degenerate faces, unintended disjoint floating bodies. |
| **2a. Dimensions & Mass** | `BBox`, `volume`, `surface_area`, `center_of_mass`, hole/cylinder inventory from `entities()` | 10–50 ms | Wrong overall size, missing/undersized bores, inverted cuts. |
| **2b. Assembly Checks** | Pairwise `interference()` (boolean overlap > `1e-3 mm³`) & `min_distance()` vs clearance/contact rules | 50–300 ms | Colliding gears/links, floating fasteners, zero-clearance interference fits. |
| **2c. Parametric Sweep** | Re-run `model.py` at boundary samples of declared `PARAMS` (e.g., min/mid/max) | 0.2–1.5 s | Brittle hardcoded coordinates or fragile edge indices that break when a user drags a slider. |
| **3. Multi-View Visual** | Standardized PNG contact sheet (shaded + crisp dark B-Rep edges + triad + overall dimensions) checked by VLM | 0.5–2 s render + VLM call | Semantic/functional flaws invisible to scalars: wrong edge filleted, inverted mounting flange, blocked bolt access, unprintable geometry. |

### Agent Tool Surface (Shared by Built-In Loop & MCP Server)

Six minimal tools—no bespoke per-feature CAD commands:
1. `build_and_verify(path, params_override?, run_sweep?)` → `BuildReport` JSON + contact sheet path.
2. `inspect_entities(body, kind, filter?)` → filtered `EntityDescriptor` list (for diagnosing why a selector missed or verifying hole radii/positions).
3. `measure(body_a, body_b?)` → exact `min_distance`, `interference`, and `mass_properties`.
4. `render_custom_view(camera, section_plane?, highlight_entities?, bodies?)` → focused PNG when the agent needs a close-up or cross-section.
5. `export_step(output_path)` → AP214/AP242 STEP + roundtrip validity check.
6. `get_human_selection()` → latest `SelectionContext` clicked in the browser viewer.

---

## 5. The Eval Harness

No feature, DSL change, prompt tweak, or kernel swap ships on intuition. Every change is scored on a versioned benchmark corpus under `evals/`.

### Eval Corpus (Starting Set: 20 Real Parts Across 4 Tiers)

| Tier | Scope | Initial Cases (including seeds from `reference/partbench`) |
| :--- | :--- | :--- |
| **Tier 1: Prismatic & Revolved** (6) | Core sketches, extrudes, revolves, holes, fillets/chamfers | L-bracket with gusset & counterbores; clevis (`v24-clevis`); bolted pipe flange (`v24-flange`); stepped pulley (`v24-stepped-pulley`); motor mount plate; shaft collar with split clamp. |
| **Tier 2: Complex B-Rep & Parametric** (5) | Shell, draft, loft, sweep, patterns, strong parametric invariants | Shelled enclosure lid with bosses & ribs; lofted round-to-square duct; swept tube manifold; parametric involute spur gear (`z, module, bore`); drafted cast housing. |
| **Tier 3: Multi-Part Assemblies** (4) | Multi-body reuse, transforms, clearances, articulated/meshing geometry | 2:1 spur gearbox (`gearbox-trial`); tabletop articulated robot arm (`robot-arm-trial`); pillow-block bearing assembly; bench vise subassembly. |
| **Tier 4: Revisions & STEP Import-Edit** (5) | Targeted diffs, face-pick edits, imported STEP modification | Gearbox 2:1 → 3:1 keeping input gear; robot arm upper span 160 → 180 mm & jaw opening 20 → 35 mm; face-pick flange thicken + bolt pattern; add keyway to imported STEP shaft; Radial Engine STEP import latency/fidelity stress test (`engine-step-trial`, 266 solids). |

### Case Format & Grading

Each case (`evals/cases/<id>/`) contains:
- `prompt.md` — natural-language brief (+ optional starter `model.py`, `selection.json`, or input `.step`).
- `checks.py` — independent Python verifier run in a fresh subprocess on the agent's produced `model.py`:
  - **Hard gates (binary pass/fail):** valid manifold B-Rep, bounding box & mass/volume tolerances, topological feature assertions (e.g., `4` cylindrical holes of `Ø5.5 ± 0.05 mm` on a `60 mm` bolt circle), zero unintended assembly interference, STEP export + reimport fidelity, and **held-out parameter-sweep assertions** (parameters not revealed in the prompt, proving true parametric intent rather than hardcoded geometry).
  - **Revision locality (Tier 4):** diff size + invariant assertions confirming untouched bodies/features did not regress.
- `rubric.yaml` — 3–5 binary visual checks evaluated on the 6-view contact sheet (calibrated VLM judge, periodically spot-checked by humans).

### Two Orthogonal Eval Modes

1. **Agent Eval (`eval run --mode=agent --kernel=occt`):** Measures `(model, prompt, loop, dsl)` quality. Reports `pass@1`, `pass@k` (within iteration budget), parametric-sweep pass rate, visual rubric score, median iterations, tokens, and wall-clock time.
2. **Kernel Eval (`eval run --mode=kernel --kernels=occt,smlib,rust_brep`):** Runs the *exact same* golden `model.py` scripts from the corpus across multiple kernel backends. Reports rebuild pass rate, B-Rep validity, fillet/boolean survival, STEP roundtrip volume drift, and p50/p95 build latency. This directly answers when SMLib or next.BREP.io is ready to replace OCCT.

---

## 6. Tech Stack Choices & Reasoning

| Layer | Choice | Why |
| :--- | :--- | :--- |
| **Core Language & Env** | **Python 3.12+**, managed via **`uv`** | Code-as-CAD scripts are Python; LLMs are strongest in Python; native C++/Rust bindings (`OCP`, `SMLib`, `PyO3`) work without WASM bottlenecks; `uv` gives fast, reproducible lockfiles. |
| **Initial Kernel** | **Native OCCT via `cadquery-ocp` (`OCP`)** | Prebuilt native wheels across Linux/macOS/Windows; full XCAF STEP AP214/242; 10–50× faster than Partbench's OCCT/WASM (no 32-bit memory ceiling). Wrapped *inside* `cad/kernel/occt.py`—never exposed directly to scripts. |
| **Declarative Params** | **Python `dataclass` / `Pydantic` (`PARAMS`)** | Standard Python types give static checking, bounds/units metadata (`Param(default=10, min=4, max=30, unit="mm")`), JSON Schema for the UI parameter panel, and sweep bounds for verification. |
| **Headless Renderer** | **`pyvista` / `vtk` offscreen (OSMesa)** | Deterministic software rendering on headless Linux/CI with zero GPU or Chromium dependency; native crisp polyline rendering for B-Rep crease edges; ~100–300 ms per 6-view contact sheet. |
| **Local API & Live Sync** | **FastAPI + WebSocket** | Tiny (~200 LOC) local daemon serving `.glb` + `pick_map.json`, watching `model.py`, streaming build reports/progress, and relaying human face-picks + parameter updates. |
| **Thin Human Viewer** | **Vite + React + TypeScript + Three.js** | ~1.5–2k LOC total. Three.js handles orbit/ortho/section planes/instancing/raycasting out of the box—no reason to maintain custom WebGL2 matrix/shader/picking code. |
| **IPC / Mesh Format** | **Binary `.glb` + compact JSON/typed `PickMap`** | Standard GPU-ready mesh transfer with triangle-to-face and segment-to-edge lookup arrays for instant exact face/edge picking. |
| **Agent Integration** | **Direct Python loop + thin MCP stdio server** | Built-in loop powers automated evals and the viewer's prompt box; MCP exposes the same 6 tools to external coding agents (Claude Code, Codex, Antigravity, etc.). |
| **Versioning / Storage** | **Plain files + Git** | Zero custom binary project container, zero schema migrations, zero crash-recovery subsystem. |

---

## 7. What to Reuse from `reference/partbench` vs. Drop

`reference/partbench` taught us where complexity explodes. We take its real-world test problems and pick-map insights, and drop ~98% of its code.

### Drop (~290k LOC)

| Partbench Package / Asset | LOC | Why Drop |
| :--- | ---: | :--- |
| `packages/cad-core` | 113,666 | Custom JSON document model, transactions, undo/redo, feature recipes, `.wcad.v2` format → **replaced by `model.py` + Git**. |
| `apps/web` | 80,120 | Full browser CAD workbench, OPFS caches, crash recovery, dual-pipeline promotion, 2D drafting UI → **replaced by ~2k LOC thin viewer**. |
| `packages/agent-adapter`, `cad-protocol`, `mcp-adapter` | 48,860 | Custom `CADOps` command schemas & semantic diffs (which caused the 1,763-op gearbox revision) → **replaced by direct Python edits + 6 build/inspect tools**. |
| `packages/occt-wasm`, `cad-runtime`, `geometry-worker` | 34,080 | Browser OCCT/WASM wrapper, worker scheduling, progressive STEP chunking → **replaced by native Python kernel in a subprocess**. |
| `packages/geometry-kernel` | 8,243 | OCCT-shaped TS request/response union types → **replaced by our ~300 LOC Python `Kernel` protocol**. |
| `packages/sketch-solver` | 4,309 | Custom pure-TS 2D constraint solver → **replaced by parametric Python expressions** (add a dedicated solver later *only* if evals prove under-constrained sketches need it). |
| `packages/renderer` & `renderer-mesh-bridge` | 3,099 | Custom WebGL2 + Canvas 2D fallback renderer → **replaced by Three.js** (keep only the `RenderExactPickMap` concept). |
| `docs/cad-feature-matrix.json` & 339-feature checklist | ~32k lines | Pro-CAD feature parity chase → **replaced by the 20-part eval corpus**. |

### Reuse / Port (High Leverage, Zero Code Debt)

1. **Real-part briefs & revision benchmarks** — port directly into `evals/cases/`:
   - `examples/gearbox-trial/designer-brief.md` (2:1 → 3:1 spur gearbox revision)
   - `examples/robot-arm-trial/` (articulated arm + 160 → 180 mm link & jaw revision)
   - `examples/engine-step-trial/source.json` (MIT 266-solid Radial Engine STEP stress test)
   - `scenarios/v24-{clevis,flange,stepped-pulley}.json` and `v25-{loft,sweep,shell,draft,pattern}.json` as concrete geometric feature targets.
2. **Exact `PickMap` layout** — adopt the clean binary-range design from `packages/renderer/src/index.ts` (`faceTriangleRanges`, `edgePointRanges`, per-entity geometric signatures) for mapping browser raycasts to exact B-Rep faces/edges + source provenance.
3. **Verification discipline** — carry forward Partbench's hard-won rule from `docs/verification.md`: never mock geometry or accept API "ok" as proof; require real B-Rep validity, exact measurements, STEP roundtrip, and inspected multi-view renders.

---

## 8. Phased Build Plan

### Phase 1 — Walking Skeleton *(Smallest First Milestone, ~1–2 weeks)*
**Goal:** Prove the code-as-CAD → swappable native kernel → hard verification signals pipeline end-to-end with zero UI.
- Implement `cad/kernel/protocol.py` + `cad/kernel/occt.py` (2D wires/faces, primitives, extrude, revolve, boolean, fillet, chamfer, transform, mirror, queries, validate, mass props, interference, tessellate + `PickMap`, STEP export).
- Implement minimal `cad/dsl/` (`Param`, `Sketch`, `Part`, `Assembly`, geometric selectors, source-line provenance).
- Implement `cad/runtime/` subprocess runner, `BuildReport` JSON, `.glb` + `pick_map.json` writer, and headless 6-view PNG contact-sheet renderer.
- Author **5 Tier-1 eval parts** + automated `checks.py` verifiers; wire `cad build model.py` CLI.
- **Done when:** All 5 Tier-1 parts build via CLI in <2 s each, pass all Stage 0–2 checks + STEP export, and emit clean 6-view contact sheets with crisp B-Rep crease edges.

### Phase 2 — Agent Loop & Real-Part Eval Harness *(~2 weeks)*
**Goal:** Close the autonomous edit-verify-fix loop and establish quantitative baselines.
- Build `cad/agent/` loop (Stages 0–3, bounded retries, VLM visual critic, git checkpoint/rollback) and thin MCP server exposing the 6 tools.
- Expand `evals/` to all **20 cases across Tiers 1–4** (adding `loft`, `sweep`, `shell`, `draft`, and `import_step` to `OcctKernel` + DSL as required by the corpus) plus held-out parameter-sweep grading.
- Build `eval run` scorecard CLI (pass rate, sweep robustness, revision locality, latency, token cost).
- **Done when:** Agent loop passes ≥80% of Tier 1–2 and ≥50% of Tier 3–4 tasks autonomously on `OcctKernel`, with reproducible JSON scorecards.

### Phase 3 — Thin Human Surface *(~1–2 weeks)*
**Goal:** Deliver the minimal interactive workflow: view, point at a face to edit, and tweak parameters.
- Build local FastAPI/WS daemon watching `model.py` and streaming `.glb`, `PickMap`, `PARAMS` schema, and `BuildReport`.
- Build minimal Vite + React + Three.js viewer (~2k LOC): orbit/standard views, section plane, edge overlay, **face/edge click highlight → `SelectionContext` + natural-language edit box** wired to the agent loop, and auto-generated **parameter panel** (slider/input → rebuild → commit/revert).
- **Done when:** A human can open a Tier-3 assembly, drag a parameter slider to rebuild in <1 s, click a specific face and prompt a geometric change, watch the agent patch and verify `model.py`, and export STEP.

### Phase 4 — Second Kernel Backend & Head-to-Head Eval *(~2–3 weeks)*
**Goal:** Validate kernel swappability and let eval data decide whether to migrate off OCCT.
- Implement `cad/kernel/smlib.py` (NVIDIA USD BRep) and/or `cad/kernel/rust_brep.py` (next.BREP.io via `PyO3`) against the unchanged `Kernel` protocol.
- Run `eval run --mode=kernel` across all 20 canonical scripts + Radial Engine STEP import benchmark comparing pass rate, fillet/boolean survival, STEP accuracy, and p50/p95 build latency.
- **Done when:** The exact same Python part scripts run unmodified on ≥2 kernels and produce a side-by-side eval scorecard guiding kernel selection.
