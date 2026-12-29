# F017: Fix Wave 2 Review Findings (Param Sweep Default & Countersink/Through-All Hole Cutters)

**Fixes:** T015 (`8d5a6f9`), T018 (`7a307d9`)
**Dependencies:** T015, T018

## Problem Summary

# Wave 2 review

## 8d5a6f9 · T015
VERDICT: FIX_NEEDED

- **High — A sweep can pass without checking the default pose.** `cad/dsl/params.py:115–125` always skips the declared default, even when an override replaces it in the initial build. Reproduced with `pose = Param("bad", choices=["bad", "good"])` and an assertion that fails only for "bad". With `--param pose=good --sweep`, the build checks "good" twice and reports success. Include the default configuration when overrides displace it, and deduplicate against the actual initial build.

## 7a307d9 · T018
VERDICT: FIX_NEEDED

- **High — Countersinks gouge nearby raised features.** `cad/dsl/features.py:132–138` extends the taper 1 mm above the entry face. A 4/8 mm 90° countersink reaches radius 5 above the intended 4 mm rim. On a 10 mm plate drilled at `Plane.xy(10)`, adding a 3 mm raised step starting at x=4.1 increased OCCT removal from 159.174 to 160.410 mm³. Both solids validated. Limit the above-face extension to the entry footprint and test that the step remains intact.
- **Medium — A valid M3 countersink fails at the depth boundary.** `cad/dsl/features.py:127–129` computes 1.5000000000000002 mm for the normal M3 seat, so `metric_clearance_hole("M3", head="csink", depth=1.5)` raises `ValueError`. Allow floating-point roundoff at equality while rejecting genuinely shallow holes.
- **Medium — Through-all holes can silently miss the stock.** `cad/dsl/features.py:55–57,89–92` sizes the cutter from the bounding-box diagonal alone. On a centered 20 × 20 mm plate spanning z=0…10, `hole(2, plane=Plane.xy(50))` removed zero volume in OCCT. Include the distance from the cutter start to the farthest bounding-box corner projected along the drilling direction.


## Files to Modify

- `cad/dsl/params.py`
- `cad/dsl/features.py`
- `tests/test_dsl_params_clearance.py`
- `tests/test_features_and_sketch.py`

## Acceptance Criteria

1. Regression test for each of the 4 findings above (failing before, passing after).
2. `pytest tests/test_dsl_params_clearance.py tests/test_features_and_sketch.py tests/test_dsl.py -q` and `ruff check cad tests` 100% green.
