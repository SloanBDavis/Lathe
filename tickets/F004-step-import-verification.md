# F004 — Verify that Tier 4 models use the STEP fixture

**Source** [T012](T012-eval-corpus-tier3-and-tier4.md), commit `fc154cf1913f789293ced10b77b6533ebd62ec5f`.

## Reproduced failure

In a temporary copy of `evals/cases/t4_step_shaft_keyway/golden_model.py`, replace the shaft assignment with the following code inside the same feature block.

```python
if False:
    shaft = Part.import_step("fixture.step")["shaft"]
shaft = Part.cylinder(15, 80).union(Part.cylinder(10, 30).translate(0, 0, 80))
```

With the normal fixture, OCCT builds this model and `run_checks` returns `passed=True`. The shared `step_import` gate accepts any matching AST call, even when the model never reads the STEP file.

## Fix

- In `evals/cases/_t3_t4.py`, strengthen `grade` for both cases declaring `fixture_module`. Keep the existing `step_import` gate and public `run_checks(model_path, report, kernel_name="occt", starter_model_path=None)` result contract. Verify that generated geometry depends on the supplied fixture. For example, build a temporary copy with a translated version of the same named STEP solids using sandboxed `build_model` with `use_cache=False` and `render_views=False`. Translate along Z so the shaft end moves while the keyway stays within the journal. Check that the shaft end or each engine body's bounds follow the translation. Fail the gate on probe failure. Leave the original fixture untouched.
- In `tests/test_eval_cases_t3_t4.py`, add `test_step_import_requires_fixture` covering the reproduction and an executed import whose result is discarded before rebuilding the shaft. Assert the candidate builds successfully and both `step_import` and overall `passed` are false. Keep both genuine STEP goldens passing.

## Acceptance

Run from the repository root. Each command must exit 0.

```bash
uv run pytest tests/test_eval_cases_t3_t4.py -v -k test_step_import_requires_fixture
uv run pytest tests/test_eval_cases_t3_t4.py -v
uv run ruff check evals/cases/_t3_t4.py evals/cases/t3_* evals/cases/t4_* tests/test_eval_cases_t3_t4.py
```
