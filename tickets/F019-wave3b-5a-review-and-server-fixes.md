# F019: Fix Wave 3B–5A Review Findings (F017, T017, T020, T021) and Server Param Revert Bug

**Fixes:** F017 (`15cd5a5`), T017 (`76e5f7f`), T021 (`7bdbb7b`), T020 (`0df9a25`), and server `/api/params/revert`

## Problem Summary

Astra's post-commit review reproduced 6 real correctness bugs:

1. **High (F017) — Module-level parameter read can still hide a failing default.**
   In `tests/test_dsl_params_clearance.py::test_sweep_checks_displaced_default_once`, if a model calls `PARAMS.from_overrides({})` at module scope before `def build(params)`, `cad/dsl/params.py` remembers the first call via `setdefault`, causing `verify` sweep deduplication to skip checking the failing default when an override is active. Deduplicate against the worker's actual `report.params_values` (or the active build's resolved overrides rather than the first module-level `from_overrides` call).

2. **High (T017) — BOM silently applies the first density to every same-named material.**
   In `cad/dsl/assembly.py`, `Assembly.bom()` groups by `material.name` and computes one unit mass, so two instances using `Material("X", 1)` and `Material("X", 2)` get total BOM mass 2 g while `Assembly.mass_properties().total_mass_g` gives 3 g. Include density (e.g., `round(material.density_g_cm3, 9)` or `material.density_g_cm3`) in the BOM grouping key (or reject conflicting densities for the same key) so `bom().total_mass_g` always matches `mass_properties().total_mass_g`.

3. **High (T021) — Variable fillet interior stations rescale to endpoints.**
   In `cad/kernel/_occt_features.py`, calling `fillet_variable([edge], [(0, 1), (0.5, 4)])` or `[(0.5, 1), (1, 4)]` produces the exact same geometry as `[(0, 1), (1, 4)]` because OCCT rescales the supplied station range when `0.0` or `1.0` is omitted. Anchor the law at both endpoints `0.0` and `1.0` (e.g., clamping to the nearest station radius at `0.0` and/or `1.0` when omitted) so interior stations retain their true normalized parameter positions along the edge.

4. **Medium (T020) — Trimmed ellipses cannot be closed fluently.**
   `Sketch().ellipse(10, 5, end_deg=180).close().extrude(1)` raises `Open profile` and `Wire3D().ellipse(10, 5, end_deg=180).close().to_wire()` remains open because neither `Sketch.ellipse()` nor `Wire3D.ellipse()` updates the start/cursor positions for trimmed elliptical arcs. Update start (if unset) and cursor to the exact start/end points of trimmed elliptical arcs (for full 360° ellipses, leave cursor behavior clean).

5. **Medium (T020) — Existing `Part.sweep` and `Part.loft` keyword calls break.**
   `Part.sweep(profile_sketch=p, path_sketch=s)` and `Part.loft(sketches=[p, q])` raise unexpected-keyword `TypeError`. Preserve `profile_sketch`, `path_sketch`, and `sketches` as backward-compatible keyword aliases in `cad/dsl/part.py`.

6. **High (Server) — `/api/params/revert` keeps overridden parameter values.**
   `tests/test_server.py::test_params_override_revert_and_commit` fails because `cad/server/app.py` passes `None` through `_run_build`, and `CadToolset._target` (`cad/agent/tools.py`) only replaces overrides for non-`None` inputs, reusing the previous override (`width=20.0`). Pass an explicit empty mapping `{}` when reverting to disk parameters (or handle explicit reset cleanly) so revert restores the original volume and `tests/test_server.py` passes 100%.

## Acceptance Criteria & Regression Tests

Add a regression test for EACH of the 6 bugs above:
1. Module-level `PARAMS.from_overrides({})` + override sweep still catches failing default (`tests/test_dsl_params_clearance.py`).
2. Same-name materials with different densities produce matching `bom().total_mass_g` and `mass_properties().total_mass_g` (`tests/test_materials_bom.py`).
3. `fillet_variable` with `[(0, 1), (0.5, 4)]` vs `[(0.5, 1), (1, 4)]` vs `[(0, 1), (1, 4)]` produces distinct volumes and distinct midpoint setbacks (`tests/test_advanced_fillets_offset.py`).
4. `Sketch().ellipse(10, 5, end_deg=180).close().extrude(1)` yields volume `25 * pi` mm³ and `Wire3D().ellipse(10, 5, end_deg=180).close().to_wire()` is closed (`tests/test_curves3d_sweep_loft.py`).
5. `Part.sweep(profile_sketch=..., path_sketch=...)` and `Part.loft(sketches=[...])` both succeed (`tests/test_curves3d_sweep_loft.py`).
6. `tests/test_server.py::test_params_override_revert_and_commit` passes.
