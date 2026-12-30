# T030: Kernel Robustness, Logged Recovery & History-Preserving Healing

**Dependencies:** T027, T029 (uses T027's 50+ case stress corpus as its acceptance gate and builds cleanly after T029's `occt.py` / `_worker.py` refactors)

## Scope

Harden `OcctKernel` against real-world B-Rep failure modes (coplanar/tangent booleans, near-limit fillets/chamfers, tight shells/offsets) with structured, **explicitly logged** recovery strategies and provenance-preserving healing.

### Critical Architectural Invariant
> **Fallbacks must NEVER silently change geometry.** Every recovery strategy triggered inside the kernel MUST record a structured `FallbackRecord` into the kernel's fallback log, which `_worker.py` attaches to `BuildReport.fallbacks` and `cad build` surfaces in both human-readable and `--json` output. Dimensional changes (such as reducing a requested fillet or chamfer radius) are **strictly opt-in** (`allow_radius_fallback=False` by default) and mark `geometry_changed=True`.

1. **Structured Fallback Telemetry (`cad/kernel/protocol.py`, `cad/runtime/models.py`, `cad/runtime/_worker.py`, `cad/cli.py`)**:
   - Add frozen `FallbackRecord` dataclass to `cad/kernel/protocol.py` and `FallbackReport` Pydantic model to `cad/runtime/models.py`.
   - Add `fallbacks() -> list[FallbackRecord]` and `clear_fallbacks() -> None` to `Kernel` protocol (implemented in `OcctKernel`, `ManifoldKernel`, `_NativeAdapter`).
   - Populate `BuildReport.fallbacks: list[FallbackReport]` in `cad/runtime/_worker.py` after build execution and display a `Fallbacks (N):` section in `cad/cli.py:_format_build_summary()`.
   - Wire `evals/stress/runner.py` to capture `kernel.fallbacks()` / `report.fallbacks` for every stress case.
2. **Multi-Stage Boolean Recovery (`cad/kernel/_occt_bop.py`)**:
   - Add backward-compatible keyword-only `allow_fallback: bool = True` to `boolean()` (and `Part.union`/`cut`/`intersect`).
   - Primary attempt runs unchanged with user-supplied `fuzzy_tol`, `glue`, `simplify` (zero overhead when clean).
   - If the primary attempt fails (`not IsDone()`, exception, null/empty shape, or invalid solid when inputs are valid solids) and `allow_fallback=True`, execute ordered recovery stages and accept the first stage that yields a valid closed B-Rep (`BRepCheck_Analyzer.IsValid()` + non-empty faces + positive volume when solid expected):
     - Stage 1: **Fuzzy tolerance escalation** (`1e-5`, `1e-4`, `1e-3`, skipping values `<= requested fuzzy_tol`).
     - Stage 2: **Glue-shift mode** (`glue="shift"`, `fuzzy_tol=max(fuzzy_tol, 1e-4)`) for coplanar/touching solids.
     - Stage 3: **Pre-heal + retry** (`ShapeFix_Shape` + `ShapeUpgrade_UnifySameDomain` on copies of target/tools, then retry boolean with `fuzzy_tol=max(fuzzy_tol, 1e-4)` and `SimplifyResult(True, True, 1e-5)`).
   - Every successful recovery appends a `FallbackRecord(op=f"boolean:{op}", strategy=..., reason=..., original_params=..., applied_params=..., geometry_changed=False)`.
   - If all stages fail, raise `KernelError("BOOLEAN_FAILED", "boolean", ...)` summarizing attempted strategies.
3. **Actionable Fillet & Chamfer Diagnostics + Opt-In Radius Fallback (`cad/kernel/_occt_features.py`)**:
   - Extend `KernelError.__init__` in `cad/kernel/protocol.py` with optional backward-compatible `details: Mapping[str, Any] | None = None` (`self.details: dict[str, Any] = dict(details or {})`).
   - On failed `fillet()` or `chamfer()`:
     - Run a bounded binary search (`_probe_max_feasible_radius` / `_probe_max_feasible_chamfer`, up to 7 iterations over `(0, requested)`) to determine `max_feasible_radius` (or `max_feasible_distance`).
     - Populate `KernelError.details` with `{"requested_radius": radius, "max_feasible_radius": max_r, "faulty_edge_ids": faulty_ids, "statuses": statuses}` and include `max_feasible_radius=<val> mm` directly in the error message.
     - **Same-radius shape fallback (`allow_fallback=True`)**: for `fillet()`, if `fillet_shape == "rational"` fails, retry with `ChFi3d_QuasiAngular` at the **exact requested radius**; if that succeeds, record `FallbackRecord(op="fillet", strategy="fillet_shape_quasi_angular", ..., geometry_changed=False)`.
     - **Radius-reduction fallback (`allow_radius_fallback: bool = False` by default)**: ONLY when the caller explicitly passes `allow_radius_fallback=True` (and `max_r >= requested * min_radius_ratio`, default `min_radius_ratio=0.25`), rebuild using `applied_r = round(max_r * 0.95, 6)` and record `FallbackRecord(op="fillet", strategy="radius_reduction", ..., original_params={"radius": radius}, applied_params={"radius": applied_r}, geometry_changed=True)`. When `allow_radius_fallback=False` (default), ALWAYS raise `KernelError("FILLET_FAILED", ...)` with `details["max_feasible_radius"]`.
4. **Shell, 3D Offset & Thicken Recovery (`cad/kernel/_occt_features.py`)**:
   - Add backward-compatible keyword-only `allow_fallback: bool = True` to `shell()`, `offset_3d()`, and `thicken()`.
   - When the primary attempt fails or violates `_validate_closed_solid()`, run ordered recovery:
     - Stage 1: **Tolerance escalation** (`max(tol * 10, 1e-4)`, `1e-3`).
     - Stage 2: **Pre-heal + retry** (`ShapeFix_Shape` + `ShapeUpgrade_UnifySameDomain` on base, then retry at `tolerance=max(tol, 1e-4)`).
     - Stage 3: **Join-mode fallback** (`"arc"` ↔ `"intersection"` at `tolerance=max(tol, 1e-4)`, marked `geometry_changed=True` since corner blend geometry differs).
   - Validate every recovered shape with `_validate_closed_solid()` and log `FallbackRecord`.
5. **History-Preserving `heal()` (`cad/kernel/_occt_bop.py`)**:
   - Replace `return kernel._store(work)` (which passed `history=None` and severed provenance chains) with full face-history tracking across every `heal()` stage:
     - Map original `FaceId`s through `BRepBuilderAPI_Sewing` (`Modified`/`ModifiedSubShape`), `ShapeFix_Shape.Context()` (`Apply`), `ShapeFix_FixSmallFace`, `ShapeUpgrade_UnifySameDomain.History()` (`Modified`/`IsRemoved`), and `ShapeFix_Solid`.
     - For any surviving output face whose ancestor cannot be traced via OCCT reshape/history APIs, resolve via geometric correspondence (matching `geom_type`, unit normal alignment `dot >= 0.98`, and closest centroid/bbox overlap to input faces) so `kernel.last_face_history()` returns a complete `Mapping[FaceId, tuple[FaceId, ...]]`.
6. **Stress Corpus Target**:
   - Re-run T027's 50+ case stress corpus on hardened `OcctKernel`; achieve **`>= 90%` pass rate** with 100% of triggered fallbacks logged in `StressScorecard`.

## Files to Create / Modify

- `cad/kernel/protocol.py` (modify — add `FallbackRecord`, add optional `details` to `KernelError`, add `fallbacks()`/`clear_fallbacks()` on `Kernel`, add backward-compatible `allow_fallback` / `allow_radius_fallback` kwargs on `boolean`, `fillet`, `chamfer`, `shell`, `offset_3d`, `thicken`)
- `cad/kernel/_occt_bop.py` (modify — multi-stage boolean recovery with `FallbackRecord` logging; provenance-preserving `heal()`)
- `cad/kernel/_occt_features.py` (modify — max-feasible-radius diagnostic probe, opt-in `allow_radius_fallback`, same-radius shape fallback, shell/offset/thicken recovery with `FallbackRecord` logging)
- `cad/kernel/occt.py` (modify — `_fallbacks: list[FallbackRecord]`, `_record_fallback()`, `fallbacks()`, `clear_fallbacks()`, forward new kwargs)
- `cad/kernel/manifold.py` (modify — accept new optional kwargs, implement `fallbacks()` returning `[]` and `clear_fallbacks()`)
- `cad/kernel/adapters.py` (modify — forward new kwargs and `fallbacks()`/`clear_fallbacks()`)
- `cad/dsl/part.py` (modify — expose optional keyword-only `allow_fallback` on `union`/`cut`/`intersect`/`shell`/`offset_3d`/`thicken` and `allow_radius_fallback: bool = False` on `fillet`/`chamfer`)
- `cad/runtime/models.py` (modify — add `FallbackReport` and `BuildReport.fallbacks: list[FallbackReport] = Field(default_factory=list)`)
- `cad/runtime/_worker.py` (modify — collect `kernel.fallbacks()` into `report.fallbacks` during `_execute`)
- `cad/cli.py` (modify — render `Fallbacks (N):` in `_format_build_summary()` when non-empty; do NOT modify `_cmd_eval`)
- `evals/stress/runner.py` (modify — record `kernel.fallbacks()` count and entries into `StressCaseResult` and `StressScorecard`)
- `tests/test_kernel_robustness.py` (create)

## Concrete Interfaces & APIs

### 1. `cad/kernel/protocol.py`
```python
@dataclass(frozen=True)
class FallbackRecord:
    op: str
    strategy: str
    reason: str
    original_params: dict[str, Any] = field(default_factory=dict)
    applied_params: dict[str, Any] = field(default_factory=dict)
    geometry_changed: bool = False

class KernelError(Exception):
    def __init__(
        self,
        code: KernelErrorCode,
        op: str,
        message: str,
        entity_ids: Sequence[int] = (),
        details: Mapping[str, Any] | None = None,
    ):
        super().__init__(f"[{code}] {op}: {message}")
        self.code = code
        self.op = op
        self.message = message
        self.entity_ids = tuple(entity_ids)
        self.details: dict[str, Any] = dict(details or {})
```
Protocol method additions (all new parameters are keyword-only with defaults preserving 100% compatibility):
```python
class Kernel(Protocol):
    def fallbacks(self) -> list[FallbackRecord]: ...
    def clear_fallbacks(self) -> None: ...

    def boolean(
        self,
        op: Literal["union", "cut", "intersect"],
        target: ShapeId,
        tools: Sequence[ShapeId],
        *,
        fuzzy_tol: float = 0.0,
        glue: GlueMode = "off",
        simplify: bool = False,
        allow_fallback: bool = True,
    ) -> ShapeId: ...

    def fillet(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        radius: float,
        *,
        fillet_shape: FilletShape = "rational",
        allow_fallback: bool = True,
        allow_radius_fallback: bool = False,
    ) -> ShapeId: ...

    def chamfer(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        d1: float,
        d2: float | None = None,
        *,
        ref_face: FaceId | None = None,
        allow_radius_fallback: bool = False,
    ) -> ShapeId: ...

    def shell(
        self,
        shape: ShapeId,
        open_faces: Sequence[FaceId],
        thickness: float,
        *,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-5,
        allow_fallback: bool = True,
    ) -> ShapeId: ...
```

### 2. `cad/runtime/models.py`
```python
class FallbackReport(BaseModel):
    op: str
    strategy: str
    reason: str
    original_params: dict[str, Any] = Field(default_factory=dict)
    applied_params: dict[str, Any] = Field(default_factory=dict)
    geometry_changed: bool = False

class BuildReport(BaseModel):
    ...
    fallbacks: list[FallbackReport] = Field(default_factory=list)
```

## Concrete Test Cases Required

1. **`tests/test_kernel_robustness.py`**:
   - **Boolean recovery + logging**: construct a deliberately near-coplanar / micro-gap boolean that fails with `allow_fallback=False`, succeeds with `allow_fallback=True`, validates as a closed manifold solid, and logs a `FallbackRecord` with `op == "boolean:..."`, non-empty `strategy`, and `geometry_changed is False`.
   - **Fillet max-feasible-radius diagnostic (no silent shrink)**: request an oversized fillet (`r=6.0` on a `10x10x10` box or thin `4 mm` wall) with default `allow_radius_fallback=False`; assert `KernelError(code="FILLET_FAILED")` is raised, `err.details["max_feasible_radius"]` is a finite positive float `< 6.0` that actually succeeds when passed back to `fillet()`, and `kernel.fallbacks()` is empty (no silent geometry change!).
   - **Opt-in fillet radius fallback**: repeat the same oversized fillet with `allow_radius_fallback=True`; assert it succeeds with a valid solid and records a `FallbackRecord(op="fillet", strategy="radius_reduction", geometry_changed=True)` containing both `original_params["radius"]` and `applied_params["radius"]`.
   - **Chamfer max-feasible-distance diagnostic + opt-in fallback**: same invariant verified for `chamfer()` with `allow_radius_fallback=False` vs `True`.
   - **Shell / offset recovery + logging**: verify tolerance/heal fallback on a tight-tolerance shell case recovers a valid closed solid and logs a `FallbackRecord`; verify `allow_fallback=False` raises `SHELL_FAILED` without recovery.
   - **History-preserving `heal()`**: create a box split by a coplanar union or imprint, record face IDs before `heal(unify_same_domain=True)`, call `heal()`, verify `kernel.last_face_history()` is non-None and maps every surviving face back to valid ancestor `FaceId`(s) (including merged faces mapping to all merged ancestors).
   - **BuildReport & CLI surfacing**: build a model via `build_model()` that triggers an opt-in fallback (`allow_radius_fallback=True`), assert `report.fallbacks` has length >= 1, and assert `cad build model.py` stdout displays `Fallbacks (1):` and `--json` includes `"fallbacks"`.
   - **Stress corpus target**: run `run_stress_eval(kernels=("occt",))` and assert `summary.pass_rate >= 0.90` with every triggered fallback recorded in `StressCaseResult.fallbacks`.

## Acceptance Criteria & Verification Commands

```bash
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen pytest tests/test_kernel_robustness.py tests/test_bop_heal_defeature.py tests/test_advanced_fillets_offset.py tests/test_kernel_occt.py tests/test_kernel_manifold.py tests/test_cli_e2e.py -v
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen ruff check cad/kernel/ cad/dsl/part.py cad/runtime/models.py cad/runtime/_worker.py cad/cli.py evals/stress/runner.py tests/test_kernel_robustness.py
UV_PROJECT_ENVIRONMENT=/workspace/cad-agent/.venv uv run --frozen cad eval --stress --kernels occt --output /tmp/occt_stress_hardened.json
```

## Out of Scope

- Do NOT silently downgrade requested dimensions when `allow_radius_fallback=False`.
- Do NOT implement a second B-Rep kernel (SMLib / next.BREP) in this ticket.
- Do NOT touch `reference/partbench`.
