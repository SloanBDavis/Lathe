# F011 — Protect CLI model sources and eval baselines from output collisions

Fixes [T014](T014-unified-cli-and-e2e-integration.md), commit `73fadc4702c54459c5f90ca628924ed9ef3fcab2`.

## Findings

- With `view.png` or `part.step` hard-linked to a temporary copy of the flange model, `cad render` and `cad export-step` both exited 0 and replaced the Python source with binary PNG or STEP data.
- In `cad eval`, both runners write `--output` before the CLI reads `--baseline`. Using the same file erased a 0% agent baseline and reported 100% versus 100% with zero delta.

## Required changes

In `cad/cli.py`, add a shared guard `_check_output_path(source: Path, output: Path) -> None`. Reject equal resolved paths and existing aliases detected by `Path.samefile`. Raise `ValueError` naming the conflicting paths so `main` exits 1 with a clear stderr diagnostic. Allow new destinations and unrelated regular files, including absolute paths outside the model directory.

- In `_cmd_render` and `_cmd_export_step`, check the model and output before calling the toolset.
- In `_cmd_eval`, check the baseline and output when both are given, before either runner writes a scorecard.

## Acceptance

In `tests/test_cli_e2e.py`, use `tmp_path` and `_run_cad` to cover direct, symlink and hard-link collisions for render, STEP export and both eval modes. Require exit 1, a collision diagnostic and unchanged input bytes. Keep successful distinct outputs covered, including a baseline diff with a separate output.

Run from the repository root. Both commands must exit 0.

```bash
uv run pytest tests/test_cli_e2e.py -v
uv run ruff check cad/cli.py tests/test_cli_e2e.py
```
