# F015: Fix DSL & Runtime Verification Correctness, Deduplicate Interference Checks, and Add `Assembly.bbox()` / Degree Transform Helper

**Fixes:** T005, T007
**Dependencies:** F013 (Audit Wave 1 — parallel with F014)

## Problem Summary

Audit of `cad/dsl/` and `cad/runtime/_worker.py` plus benchmarking on the 82-part R21 humanoid hand (`/workspace/lathe-hand/model.py`) identified six correctness and performance defects:

1. **Runtime Stage 1 accepts multi-solid bodies (`cad/runtime/_worker.py:76, 91`):**
   - `_verify()` only checks `check.solid_count < 1`, allowing disconnected 2-solid parts to pass Stage 1 even when `allow_multi_solid` is not opted in.
   - `_export()` roundtrip check only checks `c.valid and c.is_closed_manifold` without checking `solid_count == 1` for single-solid parts.
   - `Part` and `Assembly.add` need a clean `allow_multi_solid: bool = False` opt-in so intentional multi-solid compounds (e.g., certain STEP imports) can be explicitly marked while manufactured single parts fail fast when accidentally split.

2. **Duplicate O(N²) interference computation wastes ~37% of assembly build time (`cad/dsl/assembly.py`, `cad/dsl/context.py`, `cad/runtime/_worker.py:153`):**
   - On the 82-part R21 hand (3,321 pairs, 147 bbox-overlapping), `expect_no_interference(hand)` runs `kernel.interference(shapes, 0.0)` inside `build()`, and `_worker.py:_verify()` runs the exact same query a second time — wasting **4.424 s** out of a 12.0 s build.
   - Caching pairwise/assembly interference queries on `BuildContext` keyed by exact `(shape_id_map_signature, clearance_tol)` (and per-pair `(min(id_a, id_b), max(id_a, id_b))`) eliminates the duplicate check completely.

3. **`expect_clearance(..., min_clearance=0.0)` silently passes on overlapping solids (`cad/dsl/context.py:173-185`):**
   - Two boxes overlapping by `500 mm³` have `min_distance == 0.0 >= 0.0`, so `expect_clearance("a", "b", 0.0)` records `passed=True`!

4. **`Part.loft()` silently drops sketch holes (`cad/dsl/part.py:129-131`):**
   - `Part.loft([s1, s2])` converts every sketch via `s.to_wire()`, silently discarding `_holes` and producing a solid frustum instead of a hollow loft or an explicit error.

5. **Full-assembly entity priming on filtered `cad render --body` (`cad/runtime/_worker.py:265-275`):**
   - `action == "render"` calls `_prime_entities(kernel, parts)` on all 82 parts even when `--body` selects only 2 parts and `highlights` is empty.

6. **Ergonomic gaps from R21 field notes (`LATHE_GAPS.md` #9, #10):**
   - `expect_bbox()` only accepts `Part`, not `Assembly` (and `Assembly` has no `.bbox()` method).
   - `cad.dsl` re-exports `mat4_rotate_axis` (radians) while `Part.rotate` and `Assembly.add_instance` take degrees; providing `mat4_rotate_axis_deg(axis, angle_deg, origin=(0, 0, 0))` unifies high-level DSL usage in degrees without breaking existing scripts.

## Files to Modify

- `cad/dsl/context.py` (modify)
- `cad/dsl/part.py` (modify)
- `cad/dsl/assembly.py` (modify)
- `cad/dsl/__init__.py` (modify)
- `cad/runtime/_worker.py` (modify)
- `tests/test_dsl.py` (modify)
- `tests/test_sandbox_runtime.py` (modify)

## Concrete Fixes & Interfaces

### 1. `cad/dsl/part.py`
- Add `allow_multi_solid: bool = False` field to `Part` dataclass (default `False`, preserved across `_modified` via `replace()`).
- Add `Part.as_multi_solid(self, allow: bool = True) -> Part`: returns `replace(self, allow_multi_solid=allow)`.
- Update `Part.validate(self, allow_multi_solid: bool | None = None) -> ValidationResult`:
  - Uses `self.allow_multi_solid if allow_multi_solid is None else allow_multi_solid` and calls `_kernel().validate(self.shape_id, allow_multi_solid=flag)`.
- Fix `Part.loft(cls, sketches: Sequence[Sketch], ruled: bool = False) -> Part`:
  - If any sketch has `s._holes`, convert sketches using `s.to_face()` (otherwise `s.to_wire()`). Note: `OcctKernel.loft` only uses outer wire from `FaceId`, so if `any(s._holes for s in sketches)` and `not _kernel().capabilities().name == "manifold"`, check if inner wires are dropped: specifically, if `any(s._holes for s in sketches)` and the lofted volume equals a solid outer-wire loft (or simply: when `s._holes` is non-empty, raise `ValueError("Sketch holes in Part.loft() are not supported; loft outer and inner profiles separately and cut()")` unless the kernel actually supports hollow faces — wait: let's be clean and deterministic across kernels: **pass `s.to_face()` when `s._holes` is present, and in `Part.loft`, if `any(s._holes for s in sketches)` cut the inner lofted hole(s) or raise `ValueError` if hole counts don't match!** Even better: if every sketch has the same number of holes `k > 0`, loft the outer wires and cut each lofted hole wire `0..k-1`! That works identically on BOTH OCCT and Manifold and never silently drops holes! If hole counts differ across sketches, raise `ValueError("All loft sketches must have the same number of holes")`).

### 2. `cad/dsl/assembly.py`
- Add `allow_multi_solid: bool = False` optional parameter to `Assembly.add(...)` and `Assembly.add_instance(...)` (when `True`, sets `placed = placed.as_multi_solid(True)`).
- Add `Assembly.bbox(self) -> BBox`:
  - Raises `ValueError("Empty assembly has no bounding box")` if `not self.nodes`.
  - Computes exact union `BBox` across all `node.placed.bbox()` in world coordinates.
- Route `Assembly.check_interferences(self, clearance_tol: float = 0.0) -> list[Interference]` through `current_context().check_interferences(parts, clearance_tol)` so results are cached within the build context!

### 3. `cad/dsl/context.py` & `cad/dsl/__init__.py`
- Add interference cache to `BuildContext`:
  - `_interference_cache: dict[tuple[tuple[tuple[str, int], ...], float], list[Interference]] = field(default_factory=dict)`
  - Method `check_interferences(self, parts: Mapping[str, ShapeId], clearance_tol: float = 0.0) -> list[Interference]`:
    - Key by `(tuple(sorted((name, int(sid)) for name, sid in parts.items())), float(clearance_tol))`.
    - On cache hit, return `list(cached)` without calling `self.kernel.interference(...)` again!
    - Also, if `clearance_tol == 0.0` is requested and a cached entry exists for the same `parts` key with any `tol > 0.0`, filter that cached list to `[i for i in cached if i.overlap_volume > 1e-6]` instead of re-running!
- Update `expect_bbox(target: Part | Assembly, size: Vec3, tol: float = 0.5, name: str = "")`:
  - Works seamlessly for both `Part` and `Assembly` via `target.bbox().size`.
- Fix `expect_clearance(part_a: str | Part, part_b: str | Part, min_clearance: float, name: str = "")`:
  - Compute `actual = p_a.min_distance(p_b).distance`.
  - If `actual <= 1e-9`: verify overlap via `ctx.check_interferences({"_a": p_a.shape_id, "_b": p_b.shape_id}, clearance_tol=0.0)`. If any overlap with `overlap_volume > 1e-6` exists, record `passed=False`, `message=f"Parts overlap by {overlap_volume:g} mm³"`, `actual=-overlap_volume` (or `actual=0.0` with clear overlap message)!
- Add `mat4_rotate_axis_deg(axis: Vec3, angle_deg: float, origin: Vec3 = (0.0, 0.0, 0.0)) -> Mat4` in `cad/dsl/assembly.py` (or `cad/dsl/part.py`) and export it in `cad/dsl/__init__.py`.

### 4. `cad/runtime/_worker.py`
- In `_verify(ctx, parts, report)`:
  - Validate each part with `kernel.validate(shape, allow_multi_solid=part.allow_multi_solid)`.
  - Mark Stage 1 failure (`NON_MANIFOLD`) if `not check.valid or not check.is_closed_manifold or check.solid_count < 1 or (not part.allow_multi_solid and check.solid_count != 1)`.
  - Reuse `ctx.check_interferences(shapes, clearance_tol=0.0)` instead of calling `kernel.interference(shapes, clearance_tol=0.0)` directly, eliminating the duplicate O(N²) interference pass when the script already called `expect_no_interference()`!
- In `_export(kernel, parts, output, verify)`:
  - Pass `allow_multi_solid` appropriately when validating imported bodies (if all exported parts have `not p.allow_multi_solid`, require `c.solid_count == 1` on reimported bodies).
- In `_execute(..., action="render")`:
  - Determine `selection = {n: parts[n] for n in args["bodies"]} if args["bodies"] else parts`.
  - Only call `_prime_entities(kernel, parts)` on the full assembly when `args["highlights"]` is non-empty; otherwise prime only `selection` (or skip priming all unselected parts).

### 5. `tests/test_dsl.py` & `tests/test_sandbox_runtime.py`
Add regression tests covering every fix:
- Disjoint 2-solid `Part` fails `build_model()` Stage 1 (`ok=False, stage_reached=1, code="NON_MANIFOLD"`), while `part.as_multi_solid()` passes Stage 1 (`ok=True`).
- `expect_no_interference(asm)` + `_verify()` calls `kernel.interference()` **exactly once** (verify via monkeypatch/call counter!).
- `expect_clearance("a", "b_overlap", 0.0)` FAILS when `a` and `b_overlap` overlap, while `expect_clearance("a", "b_touch", 0.0)` PASSES when they merely touch with 0 overlap.
- `Part.loft([s1_with_hole, s2_with_hole])` produces a hollow loft with exact expected volume (`outer_vol - hole_vol`), and mismatched hole counts raise `ValueError`.
- `Assembly.bbox()` and `expect_bbox(assembly, size)` pass/fail accurately.
- `mat4_rotate_axis_deg(Z, 90)` matches `mat4_rotate_axis(Z, math.pi / 2)`.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_dsl.py tests/test_sandbox_runtime.py -v
uv run ruff check cad/dsl/ cad/runtime/_worker.py tests/test_dsl.py tests/test_sandbox_runtime.py
```

## Out of Scope

- Do NOT modify `cad/kernel/*` (`F013`/`F014`).
- Do NOT modify `cad/dsl/params.py`, `cad/dsl/sketch.py`, `cad/runtime/models.py`, `cad/runtime/sandbox.py`, `cad/agent/*`, `cad/cli.py`, or `viewer/*` (`T015`/`T018`).
