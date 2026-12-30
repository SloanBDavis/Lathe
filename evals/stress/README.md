# Kernel stress corpus v2

The manifest in `v2.json` records the pre-recovery OCCT outcome of every ID. A null value means strict positive success. The two negative controls carry their required rejection codes. The harness also checks the rejection reason, so an unrelated boolean failure cannot satisfy a control.

```sh
PYTHONPATH=$PWD uv run --frozen --no-sync cad eval --stress --kernels occt,manifold --output current.json
PYTHONPATH=$PWD uv run --frozen --no-sync cad eval --suite stress --category hard_booleans,fillets_chamfers --baseline current.json
```

A completed evaluation exits successfully even when cases fail. The summary fields `total`, `passed`, `failed`, `unsupported` and `pass_rate` describe the positives. Unsupported operations stay in the denominator. Controls have independent counts and rates. Every result includes its operation, oracle version and dimensional tolerance in mm. Check `details.bodies` for topology issues and `details.sections` for occupancy probes. The adaptive volume used for near contacts can differ from the default mass estimate.

## Calibration

Three isolated OCCT 8.0.1.2 runs with a 30 s deadline agreed on status and code for every ID. The two controls passed on both kernels.

| Backend | Positive passes | Failures | Unsupported |
|---|---:|---:|---:|
| OCCT 8.0.1.2 | 57/72 | 15 | 0 |
| Manifold 4.0.0 | 25/72 | 16 | 31 |

The OCCT breakdown is 43/55 for booleans, blends, offsets and repair, 8/11 for sweep and loft diagnostics, and 6/6 for assemblies. The independent witnesses in `test_recovery_witnesses` establish eight feasible failures. They must pass the same local and topology checks as the production builders.

| Cases | Independent construction |
|---|---|
| collapsing_offset, eccentric_erosion | Subtract the expanded bore from the eroded outer cylinder at the specified end planes. |
| exhausted_round, thin_concave_return | Subtract the analytic cavity with the remaining rounded corners or return channel. |
| competing_roots | Blend each boss before adding the next one. |
| paired_lip_chamfers | Subtract two ruled lofts with opposing bevels. |
| split_stock, nozzle_seam | Unify same-domain faces after STEP import and repeat the original operation. |

The validator flags self-intersections on collapsing_side, thin_concave_return, pocket_against_wall, tight_flat_wire and mismatched_sections. The sampled sections match. Those probes cannot establish global validity. Only thin_concave_return has a separately validated witness in this group. The remaining unwitnessed failures are kissing_cross_bores, hairpin and sewn_casting. Keep these results visible when investigating the kernel. The STEP fixtures are regenerated from DSL sources on each run. No frozen STEP input is required.

## Recovery gate

```sh
PYTHONPATH=$PWD uv run --frozen --no-sync python -m evals.stress.gate baseline_stress_v2.json current.json --disabled recovery_disabled.json
```

Use full OCCT cards. For a fallback win supply a second run of the same revision with recovery disabled. The gate checks the per-ID evidence, rejects incomplete telemetry, preserves all earlier successes, requires both controls and at least 65 strict positives, and requires at least four of the eight witnessed failures to recover. A changed geometry result is excluded from strict success and reported separately. The pre-T030 baseline should fail this gate.
