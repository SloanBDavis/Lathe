# T031: Persistent Feature Identity & Feature-Tagged Selectors

**Dependencies:** T029, T030 (builds on T029's lazy `ProvenanceTracker` DAG and T030's history-preserving `heal()`)

## Scope

Give Lathe scripts stable, topology-independent feature and tag identity so faces and edges can be selected by the feature or semantic tag that created them — surviving parameter edits, topology renumbering, and full parameter sweeps without fragile coordinate or raw-index picks:

1. **Structured Feature & Tag Provenance (`cad/dsl/context.py`)**:
   - Upgrade `ProvenanceTracker` to store structured `EntityProvenance(source, features, tags, op)` per face while remaining lazy (zero `kernel.entities()` calls during modeling ops!) and 100% backward-compatible with `face_provenance(shape_id) -> dict[int, str]`.
   - Extend `feature(name: str, *, tags: Sequence[str] = ())` context manager and add `tag(*tags: str)` context manager in `cad/dsl/context.py` (exported in `cad/dsl/__init__.py`).
   - Add `Part.tag(*tags: str) -> Part` and `Part.with_feature(name: str) -> Part` so standalone solids (such as cutters or bosses constructed before a boolean) can carry semantic feature/tag identity into downstream `union`/`cut`/`intersect` operations.
2. **Complete Feature Provenance Propagation Across All DSL Ops**:
   - **Generators**: `box`, `cylinder`, `cone`, `sphere`, `torus`, `wedge`, `extrude`, `revolve`, `sweep`, `loft`, `wrap_cylinder`, `thread`, `import_step`/`iges`/`brep`/`stl` tag all generated faces with the active `feature_stack` and `tag_stack`.
   - **Booleans (`union`, `cut`, `intersect`)**:
     - Faces descended strictly from `self` retain `self`'s existing `EntityProvenance` (so cutting a `"bore"` into a `"base"` never overwrites `"base"` faces with `"bore"`).
     - Faces descended from any `tool` shape inherit the tool's `EntityProvenance` **merged with** the boolean call's active `feature_stack` and `tag_stack` (so `with feature("bore"): part = part.cut(cutter)` tags the bore faces with `"bore"` even if `cutter` was created outside the `with` block!).
   - **Standard Holes & Ribs (`cad/dsl/features.py`, `cad/dsl/part.py`)**:
     - Add optional keyword-only `feature: str | None = None` and `tags: Sequence[str] = ()` (or propagate active `with feature(...)` / `with tag(...)` blocks seamlessly) on `hole`, `counterbore_hole`, `countersink_hole`, `metric_clearance_hole`, `metric_tapped_hole`, and `rib`.
   - **Dress-up & Modifiers (`fillet`, `fillet_variable`, `chamfer`, `chamfer_angle`, `shell`, `offset_3d`, `thicken`, `draft`, `split`, `imprint`, `defeature`, `transform`, `mirror`, `heal`)**:
     - Unmodified/modified single-parent faces inherit their parent's `EntityProvenance` (including through T030's history-preserving `heal()`!).
     - Newly synthesized blend/chamfer/patch faces (0 or >=2 parent faces in `last_face_history()`) receive the active `feature_stack`, `tag_stack`, and op name.
   - **Edge Provenance Derivation**:
     - Derive each edge's features and tags from its incident faces (`kernel.edge_faces(shape_id, edge_id)` or batched face-edge incidence map) so `part.edges(feature="boss")` and `part.edges().tagged("mounting")` work cleanly without requiring separate edge-history tracking in every kernel backend.
3. **Feature- & Tag-Scoped Selectors (`cad/dsl/part.py`, `cad/dsl/selectors.py`)**:
   - Extend `Part.faces(feature: str | None = None, tag: str | None = None) -> FaceSelector` and `Part.edges(feature: str | None = None, tag: str | None = None) -> EdgeSelector`.
   - Add chainable methods on `EntitySet` (available on both `FaceSelector` and `EdgeSelector`):
     - `.from_feature(name: str, *, strict: bool = False) -> Self` (for faces: face's `features` contains `name`; for edges: at least one incident face has feature `name`, or all incident faces when `strict=True`).
     - `.tagged(tag: str, *, strict: bool = False) -> Self` (same semantics for semantic tags).
   - Add `EdgeSelector.between_features(feature_a: str, feature_b: str) -> EdgeSelector` to select intersection edges whose incident faces include both `feature_a` and `feature_b` (ideal for filleting boss-to-wall and rib-to-base junctions reliably across sweeps!).
4. **PickMap & SelectionContext Surfacing (`cad/runtime/models.py`, `cad/runtime/artifacts.py`, `cad/runtime/_worker.py`)**:
   - Add optional `features: list[str] = Field(default_factory=list)` and `tags: list[str] = Field(default_factory=list)` on `EntitySummary` and `SelectionContext` (fully backward-compatible defaults).
   - Populate `features` and `tags` when writing `pick_map.json` and when responding to `inspect_entities`.

## Files to Create / Modify

- `cad/dsl/context.py` (modify — `EntityProvenance`, `tag()` context manager, `feature(name, *, tags=())`, upgraded lazy `ProvenanceTracker` tracking features/tags/op with boolean self-vs-tool merge rules, `BuildContext.face_provenance_info(shape_id)` & `edge_provenance_info(shape_id)`)
- `cad/dsl/selectors.py` (modify — add `.from_feature(name, *, strict=False)`, `.tagged(tag, *, strict=False)` on `EntitySet` and `.between_features(feature_a, feature_b)` on `EdgeSelector`)
- `cad/dsl/part.py` (modify — add `Part.tag(*tags)`, `Part.with_feature(name)`, optional `feature`/`tag` kwargs on `Part.faces()` & `Part.edges()`, pass explicit `self` vs `tools` provenance distinction on booleans, optional `feature`/`tags` on hole/rib helpers)
- `cad/dsl/features.py` (modify — ensure hole/counterbore/countersink cutters inherit active feature/tag context cleanly)
- `cad/dsl/__init__.py` (modify — export `EntityProvenance`, `tag`)
- `cad/runtime/models.py` (modify — add `features: list[str]` and `tags: list[str]` on `EntitySummary` and `SelectionContext`)
- `cad/runtime/artifacts.py` (modify — write `features` and `tags` onto `PickMapBody` faces/edges when supplied)
- `cad/runtime/_worker.py` (modify — pass structured provenance into `write_pick_map` and `"inspect"` action)
- `tests/test_persistent_identity.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/dsl/context.py`
```python
@dataclass(frozen=True)
class EntityProvenance:
    source: str
    features: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    op: str = ""

@contextmanager
def feature(name: str, *, tags: Sequence[str] = ()) -> Iterator[None]: ...

@contextmanager
def tag(*tags: str) -> Iterator[None]: ...
```
On `BuildContext`:
```python
def face_provenance(self, shape_id: ShapeId) -> dict[int, str]: ...
def face_provenance_info(self, shape_id: ShapeId) -> dict[int, EntityProvenance]: ...
def edge_provenance_info(self, shape_id: ShapeId) -> dict[int, EntityProvenance]: ...
```

### 2. `cad/dsl/part.py` & `cad/dsl/selectors.py`
```python
class Part:
    def tag(self, *tags: str) -> Part: ...
    def with_feature(self, name: str) -> Part: ...
    def faces(self, *, feature: str | None = None, tag: str | None = None) -> FaceSelector: ...
    def edges(self, *, feature: str | None = None, tag: str | None = None) -> EdgeSelector: ...

class EntitySet(Sequence[EntityDescriptor]):
    def from_feature(self, name: str, *, strict: bool = False) -> Self: ...
    def tagged(self, tag: str, *, strict: bool = False) -> Self: ...

class EdgeSelector(EntitySet):
    def between_features(self, feature_a: str, feature_b: str) -> EdgeSelector: ...
```
Example ergonomic usage in `model.py`:
```python
with feature("base"):
    plate = Part.box(80, 60, 10)
with feature("boss", tags=("mounting",)):
    plate = plate.union(Part.cylinder(12, 20).translate(40, 30, 0))
with feature("bore", tags=("mounting", "machined")):
    plate = plate.hole(8.0, plane=Plane.xy(20), center=(40, 30))

# Stable across any parameter sweep or upstream feature insertion:
plate = plate.fillet(plate.edges().between_features("base", "boss"), 2.0)
plate = plate.chamfer(plate.edges(feature="bore").top(), 0.5)
mounting_faces = plate.faces().tagged("mounting")
```

## Concrete Test Cases Required

1. **`tests/test_persistent_identity.py`**:
   - **Core generators**: verify `part.faces(feature="base")`, `part.faces().from_feature("base")`, and `part.faces().tagged("structural")` across `box`, `cylinder`, `extrude`, `revolve`, `loft`, and `sweep`.
   - **Boolean self-vs-tool preservation**: base created under `feature("base")`, boss added under `feature("boss")`, bore cut under `feature("bore")` (testing both cutter created inside `with feature("bore")` AND cutter created outside and passed into `cut()` inside `with feature("bore")`); verify `part.faces(feature="base")`, `part.faces(feature="boss")`, and `part.faces(feature="bore")` return disjoint, exact face sets with correct geometric types (e.g., `"bore"` contains the exact cylindrical bore face).
   - **Explicit `Part.tag()` / `with tag()`**: tag mounting holes and boss faces with `"mounting"`; verify `part.faces().tagged("mounting")` and `part.edges(tag="mounting")` return exact expected entities.
   - **Edge selection & `.between_features()`**: select intersection loop via `part.edges().between_features("base", "boss")`, apply `part.fillet(..., 2.0)` inside `with feature("boss_fillet"):`, and verify the resulting fillet face is selected by `part.faces(feature="boss_fillet")` while `"base"` and `"boss"` faces remain tagged.
   - **Survival through `heal()`, `transform()`, `mirror()`, `fillet()`, `chamfer()`, and `hole()`**: apply all modifiers sequentially and verify `part.faces(feature="bore")` and `part.edges(feature="boss")` still resolve non-empty, exact target geometry.
   - **Parameter-sweep stability test**: parametric flanged housing (`PARAMS` sweeping `flange_width`, `boss_height`, `boss_offset_x`, `bore_diameter`, `rib_count` across min/mid/max) using exclusively `.from_feature(...)`, `.tagged(...)`, and `.between_features(...)` to apply boss fillets, bore chamfers, and mounting-face verification — run full `run_sweep()` and assert 100% of sweep samples build valid closed manifolds with exact expected filleted/chamfered features.
   - **Revision stability test**: build v1 of a part selecting `part.edges(feature="bore").top()` for a chamfer; then insert two extra pockets and a step earlier in the model (changing face/edge counts and entity numbering completely) and verify the exact same `part.edges(feature="bore").top()` selector still chamfers only the bore edge without touching any other feature.
   - **PickMap & `inspect_entities` integration**: run `build_model()` and verify `pick_map.json` populates `features` and `tags` on `EntitySummary` while keeping `provenance` string backward-compatible.
   - **Zero-regression on `ManifoldKernel`**: verify basic `.from_feature()` / `.tagged()` works via signature fallback on `ManifoldKernel` without raising.

## Acceptance Criteria & Verification Commands

```bash
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen pytest tests/test_persistent_identity.py tests/test_dsl.py tests/test_sandbox_runtime.py tests/test_runtime_artifacts.py tests/test_performance.py -v
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen ruff check cad/dsl/ cad/runtime/models.py cad/runtime/artifacts.py cad/runtime/_worker.py tests/test_persistent_identity.py
```

## Out of Scope

- Do NOT degrade T029's `<= 5.0 s` humanoid_hand build time (keep provenance recording lazy so modeling ops never call `kernel.entities()`).
- Do NOT touch `reference/partbench`.
