# F005 — Preserve complete rendered cache entries and repair F003 acceptance

**Fixes** F003, commit `76e8e25503d4f01d8329a99bcfe05ec2754962c3`.

## Findings

In `cad/runtime/sandbox.py`, `build_model()` replaces the GLB and pick map before evaluating `preserve_rendered`. A model reading a local height file can change geometry under the same cache key. With a 10 × 4 box, change height from 3 to 6 between a rendered build and `run_sweep(path)`. The sweep passes and replaces the GLB. The next rendered cache hit still reports volume 120 and shows the old contact sheet.

The F003 inline Bash command also exits 1 at Python line 70. Bash and Python both process the backslashes in the logging fixture, producing an unterminated string in `cached.py` line 4. The raw-string change below passed the full inline check.

## Changes

- In `cad/runtime/sandbox.py`, decide whether to preserve a valid rendered entry **before** publishing any files. When preserving it, leave all four files intact. Keep `run_sweep(model_path, options=None) -> SweepReport` returning fresh sample results. For direct `build_model(..., BuildOptions(run_sweep=True, render_views=False))` calls, only return artifact paths that exist after cleanup and describe the returned build. Do not change the cache key or add dependency tracking.
- In `tests/test_sandbox_runtime.py`, add `test_sweep_preserves_complete_rendered_entry` using the height fixture above and a width parameter with bounds 5 and 15. Snapshot the GLB, pick map, report and sheet bytes. Assert fresh sweep volumes of 120 and 360, unchanged cached bytes and a subsequent rendered cache hit without model execution. Keep coverage for publishing into an empty cache.
- In `tickets/F003-sandbox-runtime-correctness-fixes.md`, change `cached.write_text('''` to `cached.write_text(r'''` inside the double-quoted Bash command. Keep the existing two backslashes in `run\\n` and all assertions.

## Acceptance

Run from the repository root. Both commands must exit 0. The second executes all three F003 commands and stops on failure.

```bash
uv run pytest tests/test_sandbox_runtime.py::test_sweep_preserves_complete_rendered_entry -v
sed -n '/^```bash$/,/^```$/p' tickets/F003-sandbox-runtime-correctness-fixes.md | sed '1d;$d' | bash -e
```
