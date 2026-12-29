# T011: Eval Corpus: Tier 1 & Tier 2 Real-Part Cases (11 Parts)

**Dependencies:** T005, T007

## Scope

Author the first 11 canonical real-world mechanical engineering eval cases across **Tier 1 (6 Prismatic & Revolved parts)** and **Tier 2 (5 Complex B-Rep & Parametric parts)** from `ARCHITECTURE.md` §5 under `evals/cases/`. Every case must include a realistic `prompt.md`, a clean `golden_model.py` written purely in `cad.dsl` (zero concrete kernel imports), an independent `checks.py` verifier enforcing hard B-Rep/dimensional/topological/STEP/held-out-sweep gates, a `rubric.yaml` with 3–5 binary visual checks, and `case.yaml` metadata.

## Files to Create / Modify

Create 11 case directories under `evals/cases/`, each containing `case.yaml`, `prompt.md`, `golden_model.py`, `checks.py`, and `rubric.yaml`:
- **Tier 1 (6 cases):**
  - `evals/cases/t1_l_bracket/` — L-bracket with triangular gusset & counterbored mounting holes
  - `evals/cases/t1_clevis/` — U-shaped clevis with aligned cross-pin bores & filleted yoke (ported from `reference/partbench/scenarios/v24-clevis.json` geometric intent)
  - `evals/cases/t1_pipe_flange/` — Bolted circular pipe flange with central through-bore, raised hub & bolt-circle holes (ported from `v24-flange.json`)
  - `evals/cases/t1_stepped_pulley/` — Revolved multi-stepped pulley with belt groove, central bore & keyway/hub (ported from `v24-stepped-pulley.json`)
  - `evals/cases/t1_motor_mount/` — NEMA-style motor mount plate with central pilot bore, 4 slotted/circular mounting holes & corner fillets
  - `evals/cases/t1_shaft_collar/` — Split clamp shaft collar with bore, radial split slot & tangential clamping bolt hole
- **Tier 2 (5 cases):**
  - `evals/cases/t2_enclosure_lid/` — Shelled rectangular enclosure lid with internal corner screw bosses & stiffening ribs
  - `evals/cases/t2_duct_transition/` — Lofted round-to-square transition duct with end flanges/open passage
  - `evals/cases/t2_tube_manifold/` — Swept curved tube along a 3D/planar multi-segment path with mounting flange(s)
  - `evals/cases/t2_spur_gear/` — Parametric involute spur gear (`z` teeth, `module`, `face_width`, `bore_diameter`) with true trapezoidal/involute tooth profile
  - `evals/cases/t2_cast_housing/` — Drafted cast housing body with tapered outer walls (`draft`), mounting ears & internal pocket
- `tests/test_eval_cases_t1_t2.py` (create: validates all 11 golden models pass `build_model` + their own `checks.py` on `OcctKernel`, verifies zero concrete kernel imports in golden scripts, and validates `case.yaml` & `rubric.yaml` schemas)

## Concrete Interfaces & APIs

### Standard Case File Contract (Shared by `T011`, `T012`, `T013`)
1. `case.yaml`:
   ```yaml
   id: t1_pipe_flange
   tier: 1
   title: Bolted Pipe Flange
   tags: [revolve, pattern, holes, prismatic]
   held_out_sweeps:
     - label: larger_bore
       params: { bore_diameter: 26.0, bolt_count: 6 }
   ```
2. `prompt.md`: Clear mechanical design specification with key nominal dimensions, hole counts/diameters, functional requirements, and required `PARAMS` names (leaving `held_out_sweeps` values unrevealed in the prompt to test true parametric intent).
3. `golden_model.py`:
   - Imports ONLY from `cad.dsl` and Python stdlib (`math`, etc.).
   - Defines `PARAMS` subclass of `Params` with realistic `min`/`max` bounds and units.
   - Defines `def build(params: PARAMS) -> Part:` returning a valid manifold `Part` with `with feature("..."):` provenance tags.
4. `checks.py`:
   - Exposes exact function signature:
     ```python
     def run_checks(
         model_path: Path,
         report: BuildReport,
         kernel_name: str = "occt",
         starter_model_path: Path | None = None,
     ) -> dict[str, Any]:
     ```
   - Returns:
     ```python
     {
         "passed": bool,
         "gates": [
             {"name": str, "passed": bool, "detail": str, "actual": Any, "expected": Any}
         ],
         "metrics": {"volume": float, "body_count": int, ...},
     }
     ```
   - Every `checks.py` MUST verify hard gates:
     - `valid_manifold`: `report.ok` and all bodies `valid` & `is_closed_manifold` & expected `solid_count`
     - `bbox_tolerance`: overall bounding box matches spec within tight tolerance
     - `volume_tolerance`: volume within realistic engineering range
     - `topological_features`: verifies expected cylindrical holes/radii/counts or feature geometry from `report.bodies[*].hole_summary` / `pick_map.json`
     - `held_out_sweep`: rebuilds `model_path` at 1–2 held-out parameter overrides via `build_model(..., BuildOptions(kernel=kernel_name, params_override=..., render_views=False))` and asserts the geometry adapts accurately (e.g., volume/bbox/hole count changes monotonically as expected)
     - `step_roundtrip`: runs `export_model_step(..., verify_roundtrip=True)` and asserts roundtrip validity with `< 0.5%` volume drift.
5. `rubric.yaml`:
   ```yaml
   checks:
     - id: overall_form
       question: "Does the 6-view contact sheet show ..."
       required: true
   ```

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_eval_cases_t1_t2.py -v
uv run ruff check evals/cases/t1_* evals/cases/t2_* tests/test_eval_cases_t1_t2.py
```

`tests/test_eval_cases_t1_t2.py` MUST verify:
1. All 11 Tier 1 & Tier 2 case directories exist with all 5 required files (`case.yaml`, `prompt.md`, `golden_model.py`, `checks.py`, `rubric.yaml`).
2. Zero `golden_model.py` files import `OCP`, `manifold3d`, or any concrete kernel.
3. Every single one of the 11 `golden_model.py` scripts builds cleanly via `build_model(..., BuildOptions(kernel="occt"))` AND passes `checks.run_checks(...)` with `"passed": True` (including held-out sweeps and STEP roundtrip!).

## Out of Scope

- Do NOT create Tier 3 or Tier 4 cases (`T012`).
- Do NOT create `evals/__init__.py`, `evals/schema.py`, or `evals/runner.py` (`T013`).
- Do NOT modify `cad/` or `reference/`.
