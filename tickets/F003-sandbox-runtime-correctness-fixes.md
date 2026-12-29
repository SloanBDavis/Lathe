# F003: Fix Sandbox Runtime Entity ID Consistency, Per-Sample Sweep Isolation, Stage 1 Error Handling & Cache Preservation

**Fixes:** T007 (commit `f0521f613c315fafbf567443c9327a640a753450`)
**Dependencies:** T007

## Problem Summary

Review and verification of `cad/runtime/sandbox.py` and `cad/runtime/_worker.py` from `T007` (`f0521f613c315fafbf567443c9327a640a753450`) uncovered four concrete correctness bugs:

1. **Entity ID mismatch across `pick_map.json`, `inspect_model_entities()`, and `render_model_custom_view(..., bodies=[...])` (`cad/runtime/_worker.py:233-267`):**
   - On `OcctKernel`, edge handles are allocated incrementally on first traversal of each shape.
   - During `build_model()`, `_verify()` traverses `kernel.entities(shape, "edge")` across **all** bodies in `parts` order, assigning body 2 (`b2`) edge IDs starting after body 1 (`b1`) (e.g. `b2` edges `[34..45]` in `pick_map.json`).
   - However, `inspect_model_entities(path, "b2", kind="edge")` only queries `b2` without traversing `b1` first, returning `[22..33]`, which disagrees with both `pick_map.json` and `render_model_custom_view(..., bodies=None)`.
   - Likewise, `render_model_custom_view(path, out, camera, highlight_entities=[("b2", edge_id_from_pick_map)], bodies=["b2"])` only tessellates the filtered `selection` (`b2`), assigning `[22..33]` instead of `[34..45]`. As a result, passing an edge ID from `pick_map.json` / browser `SelectionContext` with `bodies=["b2"]` highlights **0 pixels**.

2. **Parametric sweep runs nested inside the base worker subprocess, breaking per-sample timeout, Stage 2 failure attribution, and sample process-group cleanup (`cad/runtime/_worker.py:137-166`, `cad/runtime/sandbox.py:69-105`):**
   - `_samples()` spawns up to 10 sequential sample workers *inside* the outer `"build"` worker subprocess, sharing the outer build's single `timeout_s` budget and setting `leader = action != "sample"` (`False`).
   - Consequently:
     - A brittle parametric script that enters an infinite loop at a `PARAMS` bound (e.g. `max`) hits the outer build timeout first and fails at **Stage 0 (`TIMEOUT`, `sweep=None`)** instead of recording the sample timeout and failing cleanly at **Stage 2 (`SWEEP_FAILED`, `sweep.ran=True`, `sweep.passed=False`)**.
     - A valid multi-parameter model with 10 sweep samples (e.g. 3.5s each, well under `timeout_s=30s`) exceeds the single shared 30s timeout and fails at Stage 0.
     - Because `leader=False` for `action="sample"`, `start_new_session` and `os.killpg` are disabled for sample subprocesses, so a timed-out sample's spawned child processes are not killed when that sample times out.

3. **`run_sweep()` clobbers cached `contact_sheet` metadata in `.cad-cache/<hash>/build_report.json` (`cad/runtime/sandbox.py:165-187`):**
   - `run_sweep(path)` calls `build_model(path, replace(opts, run_sweep=True, render_views=False))`.
   - Because `build_model` unconditionally overwrites `entry / "build_report.json"` even when `render_views=False`, running `build_model(path)` (`render_views=True`) followed by `run_sweep(path)` replaces `build_report.json` with a report missing `artifacts["contact_sheet"]`.
   - The next `build_model(path)` (`render_views=True`) then misses the cache and re-executes `model.py` + re-renders the entire contact sheet even though nothing changed and `views/contact_sheet.png` is still present.

4. **Stage 1 empty/void invalid bodies crash Stage 2a + zero-volume division in `_export(..., verify=True)` (`cad/runtime/_worker.py:78-116, 200-217`):**
   - When a body fails Stage 1 validation with an empty/void shape (`solid_count == 0`, void `Bnd_Box`), `_verify()` still calls `kernel.bounding_box(shape)` and `kernel.mass_properties(shape)` unconditionally, raising `KernelError("INVALID_INPUT", "bounding_box", "Bnd_Box is void")`, aborting body reporting for any remaining bodies, and appending a spurious `INVALID_INPUT` error alongside `NON_MANIFOLD`.
   - In `_export(..., verify=True)`, `drift = 100 * abs(after - before) / before` raises `ZeroDivisionError` if `before <= 0`.

## Files to Modify

- `cad/runtime/_worker.py` (modify)
- `cad/runtime/sandbox.py` (modify)
- `tests/test_sandbox_runtime.py` (modify)

## Concrete Fixes & Interfaces

### `cad/runtime/_worker.py`
1. **Deterministic entity ID priming (`_prime_entities`):**
   - Add `_prime_entities(kernel, parts: dict[str, Part]) -> None` that traverses every `part` in `parts.values()` in dict order and calls `kernel.entities(part.shape_id, "face")` and `kernel.entities(part.shape_id, "edge")`.
   - Call `_prime_entities(kernel, parts)` before executing `action == "inspect"` and `action == "render"` (matching `_verify()`'s traversal order during `"build"`), ensuring `pick_map.json`, `inspect_model_entities(...)`, and `render_model_custom_view(..., highlight_entities=..., bodies=...)` produce identical face and edge IDs across all bodies regardless of `bodies` filtering.

2. **Decouple sweep execution from inside the base build worker:**
   - Remove nested `_samples()` subprocess invocation from `_worker.py`.
   - In `action == "build"`:
     - Run `_verify(ctx, parts, report)`.
     - If `report.errors`, return `None`.
     - If `config["sweep"]`: write `model.glb` and `pick_map.json` (skipping Stage 3 contact sheet until the parent confirms the sweep passes) and return `cls.sweep_samples()` (JSON-serializable list of `[label, params_dict]`) as the worker `value`.
     - Otherwise run `_artifacts(ctx, parts, config, report)` (including Stage 3 contact sheet when `config["render"]` is `True`).
   - Add `action == "contact_sheet"` (invoked by `sandbox.py` only after a passing sweep when `options.render_views=True`) that loads the model, tessellates `parts`, renders `views/contact_sheet.png` into `config["args"]["directory"]`, sets `report.stage_reached = 3`, and records `report.artifacts["contact_sheet"] = "views/contact_sheet.png"`.

3. **Graceful Stage 1 invalid-body handling and zero-volume STEP roundtrip guard:**
   - In `_verify()`: when a body fails Stage 1 (`not check.valid or not check.is_closed_manifold or check.solid_count < 1`), guard `kernel.entities`, `kernel.bounding_box`, and `kernel.mass_properties` against `KernelError` (falling back to zero bbox `((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))`, zero volume/surface_area/center_of_mass/inertia_tensor, and empty face/edge/hole lists) so Stage 1 always emits a clean `BodyReport` and only the Stage 1 `NON_MANIFOLD` error(s) without raising a secondary `INVALID_INPUT` error.
   - In `_export(..., verify=True)`: guard `before <= 0` before computing `drift` (setting `drift = 0.0 if after == 0 else float("inf")` and requiring `before > 0` for `valid`).

### `cad/runtime/sandbox.py`
1. **Parent-orchestrated per-sample sweep subprocesses:**
   - Always run `_invoke(...)` with `start_new_session=True` (including `action == "sample"`) so every sample subprocess has its own session/process group killed cleanly via `os.killpg` on timeout.
   - In `build_model()`, when `opts.run_sweep` is `True` and the base `"build"` worker succeeds with `not report.errors`:
     - Run each `(label, sample_params)` returned by the base worker via `_invoke(..., action="sample", ...)` with its own `opts.timeout_s` and `render_views=False, run_sweep=False`.
     - Populate `report.sweep = SweepReport(ran=bool(samples), passed=all(s.ok for s in samples), samples=samples)`.
     - If `not report.sweep.passed`, append `BuildStageError(stage=2, code="SWEEP_FAILED", message=failed_labels)` and set `report.ok = False` (leaving `stage_reached == 2` and `"contact_sheet" not in report.artifacts`).
     - If `report.sweep.passed` and `opts.render_views`: invoke `_invoke(..., action="contact_sheet", ...)` to render `views/contact_sheet.png` into `tmp`, merge `report.artifacts["contact_sheet"]`, and set `report.stage_reached = 3`.
2. **Preserve cached `contact_sheet` when publishing `render_views=False` builds / `run_sweep()`:**
   - When `build_model()` publishes artifacts for `opts.render_views=False`, do not overwrite an existing valid cached `entry / "build_report.json"` (matching `content_hash` and `model_path` with an existing `contact_sheet` file) with a degraded report lacking `contact_sheet`—or have `run_sweep()` skip overwriting the cache entry's `build_report.json` when a valid rendered cache entry already exists.

### `tests/test_sandbox_runtime.py`
Add regression tests covering all four fixes:
- Multi-body `Assembly` on `OcctKernel`: edge IDs from `pick_map.json` match `inspect_model_entities(path, "b2", kind="edge")`, and `render_model_custom_view(..., highlight_entities=[("b2", edge_id)], bodies=["b2"])` renders visible highlight accent pixels (`> 0`).
- Hanging brittle parametric script (`while True: pass` at `p.width == max`, plus a spawned child process) with `run_sweep=True, timeout_s=2.0`: fails cleanly at Stage 2 (`stage_reached == 2`, `report.sweep.ran == True`, `report.sweep.passed == False`, `errors[0].code == "SWEEP_FAILED"`, hanging sample reports `TIMEOUT`, and no leaked child process survives).
- `build_model(path, BuildOptions(render_views=True))` followed by `run_sweep(path)` followed by `build_model(path, BuildOptions(render_views=True))` hits the cache on the second `build_model` call without re-executing `model.py`.
- Stage 1 empty/void shape fails cleanly at Stage 1 with only `NON_MANIFOLD` (no secondary `INVALID_INPUT` bounding-box crash).

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_sandbox_runtime.py -v
uv run python -c "
import tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
from cad.runtime import BuildOptions, build_model
from cad.runtime.models import CameraSpec, PickMap
from cad.runtime.sandbox import inspect_model_entities, render_model_custom_view, run_sweep

with tempfile.TemporaryDirectory() as td:
    td = Path(td)

    # 1. Cross-entrypoint edge ID consistency + isolated body highlight
    asm = td / 'asm.py'
    asm.write_text('''
from cad.dsl import Part, Assembly
b1 = Part.box(10, 10, 10)
b2 = Part.box(10, 10, 10).translate(20, 0, 0)
RESULT = Assembly().add('b1', b1).add('b2', b2)
''')
    r = build_model(asm, BuildOptions(kernel='occt', render_views=False))
    pm = PickMap.model_validate_json(Path(r.artifacts['pick_map']).read_bytes())
    pm_ids = [e.id for e in pm.bodies[1].edges]
    insp_ids = [e['id'] for e in inspect_model_entities(asm, 'b2', kind='edge')]
    assert pm_ids == insp_ids, f'Edge ID mismatch: {pm_ids} != {insp_ids}'
    out = td / 'hl.png'
    render_model_custom_view(
        asm, out, CameraSpec(preset='iso'),
        highlight_entities=[('b2', pm_ids[0])], bodies=['b2'],
    )
    arr = np.array(Image.open(out))
    accent = int(np.sum((arr[:, :, 0] > 230) & (arr[:, :, 1] < 140) & (arr[:, :, 2] < 60)))
    assert accent > 0, 'Expected highlighted edge accent pixels when bodies=[\"b2\"]'

    # 2. Hanging sweep sample fails cleanly at Stage 2 with per-sample timeout & child cleanup
    hang = td / 'hang_sweep.py'
    hang.write_text('''
import subprocess, sys
from cad.dsl import Param, Params, Part
class PARAMS(Params):
    w = Param(10, min=5, max=15)
def build(p):
    if p.w == 15:
        subprocess.Popen([sys.executable, '-c',
            'import time, pathlib; time.sleep(2); pathlib.Path(\"leaked_sweep\").touch()'])
        while True:
            pass
    return Part.box(p.w, 4, 3)
''')
    r_hang = build_model(hang, BuildOptions(kernel='manifold', run_sweep=True, render_views=True, timeout_s=2.0))
    assert not r_hang.ok and r_hang.stage_reached == 2
    assert r_hang.sweep is not None and r_hang.sweep.ran and not r_hang.sweep.passed
    assert r_hang.errors[0].stage == 2 and r_hang.errors[0].code == 'SWEEP_FAILED'
    assert 'contact_sheet' not in r_hang.artifacts
    time.sleep(2.2)
    assert not (td / 'leaked_sweep').exists()

    # 3. run_sweep() does not clobber cached contact_sheet build_report.json
    cached = td / 'cached.py'
    cached.write_text(r'''
from pathlib import Path
from cad.dsl import Param, Params, Part
with Path('runs.log').open('a') as f: f.write('run\\n')
class PARAMS(Params):
    w = Param(10, min=5, max=15)
def build(p):
    return Part.box(p.w, 4, 3)
''')
    r1 = build_model(cached, BuildOptions(render_views=True))
    assert r1.ok and 'contact_sheet' in r1.artifacts
    sr = run_sweep(cached)
    assert sr.ran and sr.passed
    runs_after_sweep = len((td / 'runs.log').read_text().splitlines())
    r2 = build_model(cached, BuildOptions(render_views=True))
    assert r2.ok and 'contact_sheet' in r2.artifacts
    assert len((td / 'runs.log').read_text().splitlines()) == runs_after_sweep

    # 4. Stage 1 empty/void shape fails cleanly without bounding_box crash
    empty = td / 'empty.py'
    empty.write_text('''
from OCP.TopoDS import TopoDS_Compound
from OCP.BRep import BRep_Builder
from cad.dsl import Part
from cad.dsl.context import current_context
p = Part.box(10, 10, 10)
comp = TopoDS_Compound()
BRep_Builder().MakeCompound(comp)
current_context().kernel._shapes[p.shape_id] = comp
RESULT = p.named('empty')
''')
    r_empty = build_model(empty, BuildOptions(kernel='occt', render_views=False))
    assert not r_empty.ok and r_empty.stage_reached == 1
    assert [e.code for e in r_empty.errors] == ['NON_MANIFOLD']
    assert len(r_empty.bodies) == 1 and not r_empty.bodies[0].valid

print('ALL F003 CHECKS PASSED')
"
uv run ruff check cad/runtime/sandbox.py cad/runtime/_worker.py cad/runtime/__init__.py tests/test_sandbox_runtime.py
```

## Out of Scope

- Do NOT modify `cad/kernel/*`, `cad/dsl/*`, `cad/runtime/models.py`, `cad/runtime/artifacts.py`, or `cad/runtime/renderer.py`.
- Do NOT implement the MCP server (`T008`), autonomous agent loop (`T009`), FastAPI server (`T010`), or CLI (`T014`).
