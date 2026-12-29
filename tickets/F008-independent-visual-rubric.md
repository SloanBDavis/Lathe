# F008: Grade the visual rubric independently in agent evals

Follow-up to T013, commit `b71ac57727b5d54cd4d6fba60951dee784afce43`. See ARCHITECTURE.md §5.

## Problem

In `evals/runner.py:97`, the grading subprocess always constructs
`HeuristicVisualCritic`. Its `critique_contact_sheet` method discards the brief
and rubric (`cad/agent/llm.py:256`). The agent can approve its own work and
receive 1.0 for a healthy render even if the independent grader never checks
the bracket's required center web. The in-loop critique is part of generation.

## Changes

- In `evals/runner.py`, thread `use_golden_oracle` from `_evaluate_agent_case`
  through `_run_visual_rubric_subprocess` to `_VISUAL_RUBRIC_SUBPROCESS_CODE`.
  Keep the offline heuristic for golden runs. For ordinary runs use a
  rubric-aware judge in the fresh process, e.g. an environment-configured
  `OpenAICompatibleClient.critique_contact_sheet` with the brief, contact
  sheet, report summary and YAML checks. Guard against its keyless heuristic
  fallback. Report an unavailable judge or grading failure as a case error.
- Preserve `run_agent_eval(...)` and the subprocess helper's
  `(passed, score, error)` return contract. A required check rejected by the
  judge must fail the case and lower its visual score even after loop approval.
- In `tests/test_eval_runner.py`, add `test_independent_visual_rubric` using
  a scripted agent that approves the golden bracket and a local fake VLM
  endpoint. Verify receipt of the image and required questions, then reject
  the web and assert the failed case and reduced score. Cover approval and
  missing judge credentials too. Keep golden tests offline.

## Acceptance

Run from the repository root with no external API calls. Each command must exit 0.

```bash
uv run pytest tests/test_eval_runner.py -v -k independent_visual_rubric
uv run pytest tests/test_eval_runner.py -v
uv run ruff check evals/__init__.py evals/schema.py evals/runner.py tests/test_eval_runner.py
```
