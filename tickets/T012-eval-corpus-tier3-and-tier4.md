# T012: Eval Corpus: Tier 3 & Tier 4 Assemblies, Revisions & STEP (9 Cases)

**Dependencies:** T005, T007

## Scope

Author the remaining 9 canonical eval cases covering **Tier 3 (4 Multi-Part Assemblies)** and **Tier 4 (5 Revisions & STEP Import-Edit tasks)** from `ARCHITECTURE.md` §5 under `evals/cases/`. All cases follow the exact standard case contract defined in `T011`, plus revision-locality diff checks and deterministic self-contained STEP fixtures (so CI runs 100% offline while also supporting the external 266-solid MIT Radial Engine STEP benchmark when available).

## Files to Create / Modify

Create 9 case directories under `evals/cases/`, each containing `case.yaml`, `prompt.md`, `golden_model.py`, `checks.py`, and `rubric.yaml` (plus starter files / STEP fixture generators where specified):
- **Tier 3 — Multi-Part Assemblies (4 cases):**
  - `evals/cases/t3_spur_gearbox/` — 2:1 external spur gear reduction gearbox (ported from `reference/partbench/examples/gearbox-trial/designer-brief.md`: input pinion 20T, output gear 40T, module 2.0 mm, exact center distance `m*(z1+z2)/2 = 60 mm`, input/output shafts, mounting base plate, bearing support plates, spacers; zero unintended interference, parametric `input_teeth`, `output_teeth`, `module`, `input_angle_deg` maintaining coupled mesh rotation!)
  - `evals/cases/t3_robot_arm/` — Tabletop articulated robot arm assembly (base turntable, shoulder link, upper arm span `160 mm`, forearm, 2-jaw parallel gripper with `20 mm` jaw opening; zero interference, parametric `upper_span`, `jaw_opening`, `shoulder_angle_deg`)
  - `evals/cases/t3_pillow_block/` — Pillow-block bearing assembly (cast pillow housing with slotted mounting base, outer/inner bearing rings or bushing, through-shaft, retaining collar; clearance verified between rotating shaft/bushing and housing)
  - `evals/cases/t3_bench_vise/` — Bench vise subassembly (fixed jaw body, sliding movable jaw, guide rails, lead screw with handle; zero interference, parametric `jaw_opening`)
- **Tier 4 — Revisions & STEP Import-Edit (5 cases):**
  - `evals/cases/t4_gearbox_revision/` — Includes `starter_model.py` (2:1 gearbox: 20T/40T) and `golden_model.py` (revised 3:1 gearbox: 20T/60T keeping input gear & module identical, updating output gear + center distance to 80 mm + base/supports). `checks.py` verifies revision locality (compact diff + input gear volume/bbox unchanged!).
  - `evals/cases/t4_robot_arm_revision/` — Includes `starter_model.py` (`upper_span=160, jaw_opening=20`) and `golden_model.py` (`upper_span=180, jaw_opening=35`). `checks.py` verifies base & shoulder invariants unchanged while upper arm span & jaw opening match revised spec.
  - `evals/cases/t4_flange_face_pick/` — Includes `starter_model.py` (pipe flange), `selection.json` (valid `SelectionContext` pointing to the flange face with provenance), and `golden_model.py` (thickens flange + updates bolt pattern from 4 to 6 bolts). `checks.py` verifies targeted diff & updated flange thickness + 6 bolt holes.
  - `evals/cases/t4_step_shaft_keyway/` — Includes `fixture.py` (`ensure_fixture_step(path)` deterministically generating a stepped cylindrical shaft STEP file via `OcctKernel` if absent) + `starter_model.py` + `golden_model.py` (calls `Part.import_step(...)` and cuts a rectangular keyway slot along the shaft). `checks.py` verifies STEP import + exact keyway volume removed + valid manifold + STEP export roundtrip.
  - `evals/cases/t4_radial_engine_step/` — STEP import latency & fidelity stress test inspired by `reference/partbench/examples/engine-step-trial/source.json`: includes `fixture.py` (`ensure_fixture_step(path)` generating a deterministic multi-solid radial-engine assembly STEP with ≥24 distinct named solids — crankcases, cylinders, pistons, master/articulated rods, prop shaft — for fast offline CI, plus optional `CAD_RADIAL_ENGINE_STEP` env var override pointing to the 266-solid MIT Radial Engine STEP when present), `golden_model.py` (imports all solids via `Part.import_step(...)` into an `Assembly`), and `checks.py` (verifies solid count ≥ 24, 100% valid closed manifolds, bounding box fidelity, and import/build latency budget `< 15 s`).
- `tests/test_eval_cases_t3_t4.py` (create)

## Concrete Interfaces & APIs

### Standard Case Contract (Matches `T011` and `T013`)
- Same `case.yaml`, `prompt.md`, `golden_model.py`, `checks.py` (`run_checks(model_path, report, kernel_name="occt", starter_model_path=None) -> dict[str, Any]`), and `rubric.yaml` structure as `T011`.
- Tier 4 `case.yaml` additionally includes:
  ```yaml
  starter_model: starter_model.py
  selection_file: selection.json   # optional (t4_flange_face_pick)
  fixture_module: fixture.py       # optional (t4_step_shaft_keyway, t4_radial_engine_step)
  max_diff_lines: 60               # revision locality budget checked in checks.py
  ```
- Revision locality gate in Tier 4 `checks.py`:
  - Uses `difflib.unified_diff` between `starter_model_path` (or local `starter_model.py`) and `model_path` to compute changed lines and assert diff stays below `max_diff_lines`, alongside geometric invariance checks on untouched parts.
- Tier 3 `checks.py` MUST verify:
  - Expected multi-body count (e.g., ≥6 distinct bodies for gearbox, ≥5 for robot arm)
  - Zero unintended assembly interferences (`all(i.overlap_volume <= 1e-3 for i in report.interferences)`)
  - Kinematic/parametric sweep check (e.g. rotating gearbox `input_angle_deg` or opening vise/gripper jaws rebuilds cleanly without collisions)
  - STEP assembly export + reimport roundtrip.

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_eval_cases_t3_t4.py -v
uv run ruff check evals/cases/t3_* evals/cases/t4_* tests/test_eval_cases_t3_t4.py
```

`tests/test_eval_cases_t3_t4.py` MUST verify:
1. All 9 Tier 3 & Tier 4 case directories exist with all required files.
2. Zero `golden_model.py` or `starter_model.py` files import concrete kernels (`OCP`, `manifold3d`).
3. All 9 `golden_model.py` scripts build cleanly via `build_model(..., BuildOptions(kernel="occt"))` AND pass their respective `checks.run_checks(...)` with `"passed": True` (including zero-interference assembly checks, revision locality diffs, and STEP import-edit roundtrips).

## Out of Scope

- Do NOT create Tier 1 or Tier 2 cases (`T011`).
- Do NOT create `evals/__init__.py`, `evals/schema.py`, or `evals/runner.py` (`T013`).
- Do NOT modify `cad/` or `reference/`.
