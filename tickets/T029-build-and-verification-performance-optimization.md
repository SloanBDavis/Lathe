# T029: Build and Verification Performance Optimization (`humanoid_hand` <= 5.0 s)

**Dependencies:** none (Direction A Wave 1 — parallel with T027)

## Scope

Execute a profile-guided performance optimization pass across Lathe's kernel adapter, DSL provenance/assembly layer, and build/render runtime to bring `examples/humanoid_hand/model.py` (82 bodies, 4 poses) from **~22–26 s** cold wall time down to **<= 5.0 s** (with 6-view contact sheet renders, `--no-cache`), with **zero geometry or verification regressions**.

### Profiled Leading Bottlenecks to Eliminate
1. **Eager per-op descriptor & provenance evaluation (`cad/dsl/context.py`, `cad/kernel/occt.py`)**:
   - Currently `Part._new()` / `Part._modified()` calls `ProvenanceTracker.record()`, which calls `kernel.entities(shape, "face")` after *every* intermediate DSL op. Inside `OcctKernel._descriptor()`, that invokes `BRepBndLib.AddOptimal_s` (18,679+ calls, ~4.7 s) and `BRepGProp.SurfaceProperties_s` (10,142+ calls, ~1.2 s) on thousands of intermediate shapes that are never queried.
   - **Fix (Lazy Provenance DAG)**: Change `ProvenanceTracker.record()` to append a lightweight record `(shape_id, tuple(previous), label, history)` with **zero** `kernel.entities()` calls when `kernel.capabilities().op_history` is True. Resolve `face_provenance(shape_id)` lazily on demand (walking the recorded op DAG once and caching the resolved `{face_id: label}` map per `shape_id`) only when `pick_map`, `inspect`, or a selector actually requests it! Keep signature-diff fallback for backends with `op_history == False` (e.g. `ManifoldKernel`).
   - **Fix (Cached & Fast Descriptors in `OcctKernel`)**:
     - Cache `EntityDescriptor` by `(kind, handle)` in `self._descriptor_cache`, `BBox` by `ShapeId` in `self._bbox_cache`, and `MassProperties` by `ShapeId` in `self._mass_cache` (all cleared in `close()`).
     - Avoid calling `BRepBndLib.AddOptimal_s` on every planar face and linear edge inside `_descriptor()`: for `GeomAbs_Plane` faces and `GeomAbs_Line` edges, compute exact tight bounds via `BRepBndLib.Add_s` (or vertex min/max for straight edges), reserving `AddOptimal_s` for curved surfaces/curves or top-level `bounding_box(shape)` (and pass `useTriangulation=True` when triangulation already exists!).
     - Ensure `_verify()` and `tessellate()` reuse cached descriptors rather than recomputing geometry properties twice per face/edge.
2. **Deep B-Rep copies on rigid placement (`cad/kernel/occt.py`, `cad/dsl/assembly.py`)**:
   - Currently `OcctKernel.transform()` passes `copy=True` to `BRepBuilderAPI_Transform`, deep-copying every B-Rep solid on every `Assembly.add()`, `add_instance()`, `add_joint()`, and `solve_pose()`.
   - **Fix**: For proper rigid SE(3) transforms in `OcctKernel.transform()`, use location-based sharing (`moved = base.Moved(TopLoc_Location(tr))`) with lightweight face-history mapping (`{moved_face_id: (base_face_id,)}` via ordered subshape correspondence) instead of deep-copying geometry!
   - Guard carefully: `BRepTools.Clean_s` in `_occt_interop.tessellate()` MUST NOT wipe triangulation on a shared TShape if another instance already meshed it with the same `MeshOptions`! Track `(tshape_ptr_or_index, mesh_options)` on `OcctKernel` so identical `MeshOptions` skip redundant `Clean_s` + re-meshing, and only re-mesh (or copy) when a distinct `MeshOptions` is requested on a shared prototype.
   - Verify `ShapeMap` / `_register` cleanly distinguishes located instances (`TopoDS_Shape.IsSame` compares both `TShape` and `TopLoc_Location` in OCCT) and all existing transform/export/STEP/XCAF tests pass identically.
3. **Prototype mesh reuse in `cad/runtime/_worker.py` & `cad/kernel/_occt_interop.py`**:
   - In `_worker.py:_meshes()`, when building an `Assembly`, group bodies by `(node.part.shape_id, effective_mesh_options)`:
     - Tessellate each unique prototype shape **once** (`proto_mesh`).
     - For each placed instance with rigid transform `world = assembly._world[name]`, transform `positions`, `normals` (by rotation `R`), and `edge_positions` via vectorized NumPy (`pts @ R.T + t`), sharing `indices`, `face_tri_ranges`, and `edge_seg_ranges`.
     - Map `faces` and `edges` descriptors to the placed shape's exact `FaceId`/`EdgeId` handles (matching `kernel.entities(placed.shape_id, ...)` order and IDs identically so `PickMap` and `render_custom_view` highlights never drift!).
   - In `_occt_interop.py:tessellate()`, replace per-node/per-triangle Python loops (`for i in range(1, mesh.NbNodes() + 1)`) where hot with tight local-variable bindings and pre-allocated NumPy arrays, and ensure `IMeshTools_Parameters.InParallel = True` is active.
4. **Broad-phase AABB culling for pairwise interference & clearance (`cad/kernel/occt.py`)**:
   - In `OcctKernel.interference()`, use cached shape AABBs (computing a fast conservative `BRepBndLib.Add_s` bound first when `_bbox_cache` misses, upgrading to exact `bounding_box()` only if needed) and perform **vectorized NumPy AABB overlap filtering** across all `(N, 3)` min/max bounds to produce candidate `(i, j)` pairs in `< 1 ms` instead of an $O(N^2)$ Python tuple loop.
   - Skip redundant `BRepAlgoAPI_Common` calls when `min_distance > 1e-6`, and keep exact `BRepExtrema_DistShapeShape` + `BRepAlgoAPI_Common` results bit-for-bit equivalent to existing semantics.
5. **Fast contact-sheet rendering & worker threading (`cad/runtime/renderer.py`, `cad/runtime/sandbox.py`)**:
   - Eliminate the cold per-subprocess `_vtk_available()` probe penalty (~0.5–1.5 s per fresh worker process!) by caching the probe result in a tiny temp/user-cache file keyed by `(sys.executable, vtk_version, os.environ.get("DISPLAY", ""), os.environ.get("VTK_DEFAULT_OPENGL_WINDOW", ""))` (with graceful invalidation on error).
   - If VTK offscreen is unavailable and `_rasterize()` runs, vectorize bounding-box clipping/sorting and parallelize the 6 independent contact-sheet views across a bounded `ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1))` (NumPy + Pillow release the GIL).
   - Review `OMP_NUM_THREADS` / `LP_NUM_THREADS` in `cad/runtime/sandbox.py` so OCCT's `InParallel=True` mesher/BOP thread pool is not starved while keeping `PYTHONHASHSEED="0"` and deterministic outputs.

## Files to Create / Modify

- `cad/kernel/occt.py` (modify — descriptor/bbox/mass caches, fast planar/linear descriptor bbox, zero-copy `Moved()` rigid `transform()`, vectorized NumPy AABB broad-phase in `interference()`)
- `cad/kernel/_occt_interop.py` (modify — prototype triangulation cache guard avoiding redundant `BRepTools.Clean_s`, tighter tessellation extraction loop)
- `cad/dsl/context.py` (modify — lazy `ProvenanceTracker` DAG with on-demand `face_provenance()` materialization)
- `cad/dsl/assembly.py` (modify — expose prototype/world transform cleanly for `_meshes()` reuse; avoid redundant placement copies when world matrix is unchanged)
- `cad/runtime/_worker.py` (modify — prototype mesh reuse in `_meshes()` for `Assembly` builds, avoid duplicate `entities()` calls between `_verify()` and `_artifacts()`)
- `cad/runtime/renderer.py` (modify — persistent disk-cached `_vtk_available()` probe, parallelized 6-view contact-sheet rendering / optimized rasterization)
- `cad/runtime/sandbox.py` (modify — tune worker thread env vars safely for parallel OCCT meshing while preserving memory cap & determinism)
- `tests/test_performance.py` (create — cold build-time benchmark + geometry equivalence & PickMap consistency regression tests)

## Concrete Interfaces & APIs

### 1. `cad/dsl/context.py` — Lazy `ProvenanceTracker`
```python
@dataclass(frozen=True)
class _ProvOp:
    shape_id: ShapeId
    previous: tuple[ShapeId, ...]
    label: str
    history: Mapping[FaceId, tuple[FaceId, ...]] | None

@dataclass
class ProvenanceTracker:
    labels: dict[ShapeId, dict[int, str]] = field(default_factory=dict)
    signatures: dict[ShapeId, dict[str, str]] = field(default_factory=dict)
    _ops: dict[ShapeId, _ProvOp] = field(default_factory=dict)
    _kernel: Kernel | None = field(default=None, repr=False)

    def record(
        self, kernel: Kernel, shape: ShapeId, previous: Sequence[ShapeId], label: str
    ) -> None: ...

    def resolve(self, shape: ShapeId) -> dict[int, str]: ...
```
- `BuildContext.face_provenance(shape_id)` calls `self.provenance.resolve(shape_id)` and returns a copy of `{face_id: label}`, preserving 100% backward compatibility with all existing callers (`_worker.py`, `tests/test_dsl.py`, `tests/test_sandbox_runtime.py`).

### 2. `cad/kernel/occt.py` — Internal Caches & Fast Broad-Phase
- `self._descriptor_cache: dict[tuple[str, int], EntityDescriptor]`
- `self._bbox_cache: dict[int, BBox]`
- `self._fast_bbox_cache: dict[int, BBox]` (conservative `BRepBndLib.Add_s` for broad-phase culling only)
- `self._mass_cache: dict[int, MassProperties]`
- `self._meshed_options: dict[int, MeshOptions]` (keyed by TShape index in `_reverse` or `id` guard so `tessellate()` skips redundant `Clean_s` + re-meshing when `MeshOptions` matches)
- All caches cleared in `OcctKernel.close()`.

### 3. `cad/runtime/_worker.py` — Prototype Mesh Instancing Helper
```python
def _transform_tessellation(
    proto: Tessellation,
    matrix: Mat4,
    placed_faces: tuple[EntityDescriptor, ...],
    placed_edges: tuple[EntityDescriptor, ...],
) -> Tessellation: ...
```
- Transforms `proto.positions`, `proto.normals`, and `proto.edge_positions` using `matrix` in vectorized `float32`/`float64` NumPy, reuses `proto.indices`, `proto.face_tri_ranges`, `proto.edge_seg_ranges`, and attaches `placed_faces` / `placed_edges` so `PickMap` entity IDs and centroids match `inspect_entities` identically.

## Concrete Test Cases Required

1. **`tests/test_performance.py`**:
   - **Cold build wall-time benchmark (`--no-cache`, with renders)**: run `build_model("examples/humanoid_hand/model.py", BuildOptions(use_cache=False, render_views=True, timeout_s=30.0))`; assert `report.ok is True`, `len(report.bodies) == 82`, `Path(report.artifacts["contact_sheet"]).is_file()`, and **`report.build_time_ms <= 5000.0`** (`<= 5.0 s`).
   - **No-render cold build benchmark**: run with `render_views=False, use_cache=False`; assert `report.ok is True` and `report.build_time_ms <= 3500.0`.
   - **Geometry & verification equivalence**: assert total volume, body count (`82`), zero interferences, `index_socket`/`index_splay_axle` clearance `== 0.035 mm`, and valid closed manifold on all 82 bodies across all 4 poses (`open`, `fist`, `pinch`, `opposition`).
   - **Lazy provenance & PickMap parity**: build a multi-op part and multi-instance assembly; verify `pick_map.json` face provenance strings and face/edge entity IDs match `inspect_model_entities()` identically (including on instanced/moved parts!).
   - **Per-part mesh quality isolation on shared prototypes**: place two instances of the same cylinder prototype where one uses `.with_mesh_quality(linear_deflection=0.01)` and the other uses `.with_mesh_quality(linear_deflection=0.5)`; verify fine instance still has significantly more triangles than coarse instance (proving prototype mesh caching never bleeds across differing `MeshOptions`).
   - **Broad-phase interference parity**: verify 30-body grid assembly with 2 deliberate colliding pairs and 2 tight-clearance pairs reports the exact same `Interference` list (overlap volume & min distance) as pairwise `min_distance`.
2. **Full existing regression suite**: all 531 existing tests (`tests/`) and `tests/test_humanoid_hand_example.py` MUST pass without modification.

## Acceptance Criteria & Verification Commands

```bash
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen pytest tests/test_performance.py tests/test_humanoid_hand_example.py tests/test_kernel_occt.py tests/test_dsl.py tests/test_sandbox_runtime.py tests/test_renderer.py tests/test_interop_and_meshing.py -v
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen pytest -q
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen ruff check cad/kernel/occt.py cad/kernel/_occt_interop.py cad/dsl/context.py cad/dsl/assembly.py cad/runtime/_worker.py cad/runtime/renderer.py cad/runtime/sandbox.py tests/test_performance.py
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen cad build examples/humanoid_hand/model.py --no-cache
```

## Out of Scope

- Do NOT weaken or skip any Stage 1 (`BRepCheck`, non-manifold, self-intersection) or Stage 2 (`interference`, `min_clearance`, `mass_properties`) verification checks to gain speed.
- Do NOT implement persistent warm daemon pooling across separate CLI invocations unless needed to hit `<= 5.0 s` (keep cold `--no-cache` build `<= 5.0 s`).
- Do NOT touch `reference/partbench`.
