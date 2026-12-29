# F018: Fix T016 Review Findings (Empty Pose Sweeps, Strict Overlap Tolerance, Direct Ball/Cylindrical Joint Defaults)

**Fixes:** T016 (`3cbea40`)
**Dependencies:** T016

## Problem Summary

Astra's post-commit review of `T016` reproduced 3 correctness issues on both OCCT and Manifold:

1. **High — Empty sweeps can certify a collision.** With two coincident, unrelated 1 mm cubes, `verify_poses()` fails, but `expect_poses_valid(assembly, sweep={})` records "All poses valid" with zero results. An empty mapping suppresses the default pose and generates no samples, so `all([])` passes (`cad/dsl/assembly.py`). Treat an empty sweep like an omitted sweep and reject any remaining zero-sample verification.
2. **Medium — Strict overlap tolerances silently miss collisions.** Two coincident 0.009 mm cubes pass `verify_poses(overlap_tol=0)`. Adding `min_clearance=0.001` exposes their 7.29e-7 mm³ overlap. Both kernels filter overlaps at 1e-6 mm³ before the DSL applies the requested tolerance. For stricter tolerances, query with a small positive clearance above the kernels' distance epsilon, then filter against the caller's actual thresholds.
3. **Medium — Direct joint registration has unusable defaults.** With bodies a and b, `add_joint(Joint("j", "a", "b", "ball"))` raises because the default is scalar 0.0. Cylindrical joints fail likewise (`cad/dsl/kinematics.py`). Give omitted defaults the same zero tuples as the convenience builders and retain validation of explicit malformed values.

## Files to Modify

- `cad/dsl/kinematics.py`
- `cad/dsl/assembly.py`
- `tests/test_kinematics.py`

## Acceptance Criteria

1. Regression tests covering all 3 findings on both OCCT and Manifold.
2. `pytest tests/test_kinematics.py tests/test_dsl.py -q` and `ruff check cad tests` 100% green.
