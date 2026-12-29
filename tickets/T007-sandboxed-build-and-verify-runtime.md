# T007: Sandboxed Build & Verification Runtime (`cad/runtime/sandbox.py`)

**Dependencies:** T002, T004, T005

## Scope

Implement the isolated subprocess execution and tiered deterministic verification pipeline (Stages 0–2 + Stage 3 contact-sheet generation) in `cad/runtime/sandbox.py` and `cad/runtime/_worker.py`. Given any `model.py` path, optional parameter overrides, kernel selection (`--kernel=occt|manifold|...`), and `run_sweep` flag, it runs the script in a fresh subprocess with wall-clock timeout and memory cap, executes Stages 0–2 (syntax/kernel errors, manifold validity, bbox/mass/hole inventory, pairwise assembly interference & clearances, `expect_*` assertions, parametric sweep across `PARAMS` bounds), writes `.glb`, `pick_map.json`, `views/contact_sheet.png`, and `build_report.json` into `.cad-cache/<content-hash>/`, and supports content-hash build caching.

## Files to Create / Modify

- `cad/runtime/_worker.py` (create: subprocess entrypoint invoked via `python -m cad.runtime._worker`)
- `cad/runtime/sandbox.py` (create: `BuildOptions`, `build_model(...)`, `run_sweep(...)`, `export_model_step(...)`, `inspect_model_entities(...)`, `measure_model(...)`, `render_model_custom_view(...)`)
- `cad/runtime/__init__.py` (modify: re-export `BuildOptions` and `build_model`)
- `tests/test_sandbox_runtime.py` (create)

## Concrete Interfaces & APIs

### `cad/runtime/sandbox.py`
- `@dataclass class BuildOptions`:
  - `kernel: str = "occt"`
  - `params_override: dict[str, Any] | None = None`
  - `run_sweep: bool = False`
  - `render_views: bool = True`
  - `use_cache: bool = True`
  - `timeout_s: float = 30.0`
  - `memory_limit_mb: int | None = 4096` (applied via `resource.RLIMIT_AS` / `RLIMIT_DATA` safely inside worker only if compatible with native OCCT/OpenMP virtual address reservations—specifically use `RLIMIT_DATA` or configurable soft guard so OCCT thread pools don't crash on virtual memory reservation; enforce hard wall-clock `timeout_s` via `subprocess.run(..., timeout=timeout_s)` killing the entire process group!)
  - `cache_root: Path | None = None` (defaults to `<model_dir>/.cad-cache`)
  - `linear_deflection: float = 0.05`
  - `angular_deflection: float = 0.25`
- `build_model(model_path: str | Path, options: BuildOptions | None = None) -> BuildReport`:
  - Computes `content_hash` from `model.py` source + `params_override` + `kernel` (and returns cached `BuildReport` when `use_cache=True` and `run_sweep=False` and artifacts exist).
  - Spawns `[sys.executable, "-m", "cad.runtime._worker", ...]` in an isolated subprocess passing JSON config via stdin or temp file.
  - **Stage 0 (Execution):** Loads `model.py` module, locates `PARAMS` subclass (if defined), applies `params_override`, invokes `build(params)` inside `build_context(kernel, model_file=...)` (or reads module-level `RESULT`). Catches syntax errors, Python exceptions (with exact file/line/traceback), and `KernelError(code, op, entity_ids)` into `BuildStageError(stage=0, ...)`.
  - **Stage 1 (Topology & Validity):** For each body in the `Part` or `Assembly`, runs `kernel.validate(shape)`. Records `valid`, `is_closed_manifold`, `solid_count`, `issues`. If any body fails validity, records `BuildStageError(stage=1, ...)` and sets `ok=False`.
  - **Stage 2a (Dimensions, Mass & Entity Inventory):** Computes `bounding_box`, `mass_properties`, face/edge counts, and extracts `hole_summary` (cylindrical faces with radius, axis, centroid, area) from `kernel.entities(shape, "face")`.
  - **Stage 2b (Assembly Interference & Clearances):** When >1 body exists, runs `kernel.interference(part_map, clearance_tol=0.0)` and records all pairs with `overlap_volume > 1e-3` (flagging stage-2 error if unintended interference unless explicitly permitted, or reporting in `interferences` + evaluating `expect_no_interference` / `expect_clearance` assertions).
  - **Stage 2c (Expectations & Parametric Sweep):** Evaluates all recorded `expect_*` assertions from `BuildContext`. If `options.run_sweep=True` and `PARAMS` defines numeric bounds, runs each sample from `PARAMS.sweep_samples()` in subprocesses (with `render_views=False`, `run_sweep=False`) and populates `SweepReport(ran=True, passed=all_ok, samples=...)`.
  - **Artifacts & Stage 3 Contact Sheet:** Tessellates each body, attaches `ctx.face_provenance(shape_id)`, writes `model.glb`, `pick_map.json`, `views/contact_sheet.png` (when `render_views=True`), and `build_report.json` under `.cad-cache/<content-hash>/`.
- Helper runtime entrypoints (all executed cleanly via subprocess or cached artifacts):
  - `export_model_step(model_path: str | Path, output_path: str | Path, options: BuildOptions | None = None, verify_roundtrip: bool = True) -> dict[str, Any]` (exports STEP and optionally re-imports via `kernel.import_step` to verify volume drift < 0.5% and body count match).
  - `measure_model(model_path: str | Path, body_a: str, body_b: str | None = None, options: BuildOptions | None = None) -> dict[str, Any]` (returns `mass_properties` for `body_a`, and `min_distance` + `interference` when `body_b` is provided).
  - `render_model_custom_view(model_path: str | Path, output_path: str | Path, camera: CameraSpec, section_plane: SectionPlaneSpec | None = None, highlight_entities: Sequence[tuple[str, int]] | None = None, bodies: Sequence[str] | None = None, options: BuildOptions | None = None) -> Path`.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_sandbox_runtime.py -v
uv run ruff check cad/runtime/sandbox.py cad/runtime/_worker.py cad/runtime/__init__.py tests/test_sandbox_runtime.py
```

`tests/test_sandbox_runtime.py` MUST verify:
1. Valid parametric `model.py` builds in subprocess, sets `report.ok == True`, `stage_reached >= 2`, produces `.glb`, `pick_map.json`, `views/contact_sheet.png`, `build_report.json`, and returns a cache hit on second identical call.
2. Broken `model.py` (syntax error, `KernelError`, infinite loop exceeding `timeout_s=2.0`) fails cleanly at Stage 0 with structured `BuildStageError` and never hangs.
3. Multi-part assembly with overlapping bodies detects exact `InterferenceReport(overlap_volume > 0)` in Stage 2b.
4. Parametric sweep (`run_sweep=True`) passes on a robust parametric script and FAILS cleanly on a brittle script whose geometry breaks at `PARAMS` max bound.
5. `export_model_step(..., verify_roundtrip=True)` succeeds with volume drift < 0.5%.
6. Same `model.py` builds cleanly with BOTH `options=BuildOptions(kernel="occt")` and `options=BuildOptions(kernel="manifold")` (testing kernel swappability if `ManifoldKernel` is installed, or testing `occt` unconditionally and `manifold` when available).

## Out of Scope

- Do NOT implement the MCP server (`T008`), autonomous agent loop (`T009`), FastAPI server (`T010`), or CLI (`T014`).
