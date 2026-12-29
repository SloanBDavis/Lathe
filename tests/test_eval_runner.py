"""Tests for evals/schema.py and evals/runner.py (Agent & Kernel eval modes)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cad.agent.llm import ScriptedLLMClient
from evals import (
    AgentScorecard,
    CaseEvalResult,
    KernelCaseMetric,
    KernelComparisonScorecard,
    diff_scorecards,
    discover_cases,
    format_scorecard_markdown,
    run_agent_eval,
    run_kernel_eval,
)


def test_discover_cases_counts_and_filters():
    """Verify discover_cases() finds all 20 cases (6 + 5 + 4 + 5) and filters cleanly."""
    all_cases = discover_cases()
    assert len(all_cases) == 20

    tier_counts = {
        t: len([c for c in all_cases if c.tier == t]) for t in (1, 2, 3, 4)
    }
    assert tier_counts == {1: 6, 2: 5, 3: 4, 4: 5}

    t1 = discover_cases(tiers=[1])
    assert len(t1) == 6
    assert all(c.tier == 1 for c in t1)

    t3_t4 = discover_cases(tiers=[3, 4])
    assert len(t3_t4) == 9

    subset = discover_cases(
        case_ids=["t1_l_bracket", "t4_flange_face_pick", "t4_step_shaft_keyway"]
    )
    assert [c.id for c in subset] == [
        "t1_l_bracket",
        "t4_flange_face_pick",
        "t4_step_shaft_keyway",
    ]
    by_id = {c.id: c for c in subset}
    assert by_id["t4_flange_face_pick"].selection_file == "selection.json"
    assert by_id["t4_flange_face_pick"].starter_model == "starter_model.py"
    assert by_id["t4_flange_face_pick"].max_diff_lines == 60
    assert by_id["t4_step_shaft_keyway"].fixture_module == "fixture.py"


def test_run_kernel_eval_head_to_head_and_unavailable_backends(tmp_path: Path):
    """Compare OcctKernel vs ManifoldKernel (+ unavailable smlib/rust_brep) side-by-side."""
    out_json = tmp_path / "kernel_scorecard.json"
    case_ids = ["t1_l_bracket", "t1_pipe_flange", "t1_motor_mount", "t4_step_shaft_keyway"]
    scorecard = run_kernel_eval(
        kernels=["occt", "manifold", "smlib", "rust_brep"],
        case_ids=case_ids,
        output_json=out_json,
    )

    assert scorecard.mode == "kernel"
    assert scorecard.kernels == ["occt", "manifold", "smlib", "rust_brep"]
    assert set(scorecard.per_case.keys()) == set(case_ids)

    summaries = {s.kernel: s for s in scorecard.summaries}
    occt = summaries["occt"]
    mf = summaries["manifold"]
    smlib = summaries["smlib"]
    rust_brep = summaries["rust_brep"]

    assert occt.available is True
    assert occt.total_cases == 4
    assert occt.build_pass_count == 4
    assert occt.checks_pass_count == 4
    assert occt.valid_manifold_rate == pytest.approx(1.0)
    assert occt.step_roundtrip_pass_rate == pytest.approx(1.0)
    assert occt.mean_volume_drift_pct is not None
    assert occt.mean_volume_drift_pct < 0.5
    assert occt.p50_ms > 0.0
    assert occt.p95_ms >= occt.p50_ms

    assert mf.available is True
    assert mf.total_cases == 4
    assert mf.build_pass_count >= 2
    assert mf.p50_ms >= 0.0

    # Unavailable kernels are reported gracefully without crashing the run
    for unavail in (smlib, rust_brep):
        assert unavail.available is False
        assert unavail.version == "unavailable"
        assert unavail.build_pass_count == 0
        assert unavail.checks_pass_count == 0
        assert unavail.total_cases == 4

    # KernelCaseMetric projection works on per-case results
    metric = KernelCaseMetric.from_case_result(
        scorecard.per_case["t1_l_bracket"]["occt"]
    )
    assert metric.build_ok is True
    assert metric.checks_passed is True
    assert metric.valid_manifold is True
    assert metric.step_roundtrip_passed is True

    # JSON artifact is valid and roundtrips cleanly
    assert out_json.is_file()
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    restored = KernelComparisonScorecard.model_validate(raw)
    assert restored.mode == "kernel"
    assert len(restored.summaries) == 4

    # Markdown formatter renders readable tables for all backends and cases
    md = format_scorecard_markdown(scorecard)
    assert "# Kernel Comparison Scorecard" in md
    assert "`occt`" in md
    assert "`manifold`" in md
    assert "`smlib`" in md
    assert "`t1_l_bracket`" in md
    assert "UNAVAILABLE" in md


def test_run_agent_eval_golden_oracle_end_to_end(tmp_path: Path):
    """Run full AgentLoop + checks.py + rubric.yaml pipeline with golden oracle."""
    out_json = tmp_path / "agent_scorecard.json"
    case_ids = ["t1_l_bracket", "t3_spur_gearbox", "t4_gearbox_revision"]
    scorecard = run_agent_eval(
        kernel="occt",
        case_ids=case_ids,
        use_golden_oracle=True,
        max_iterations=3,
        output_json=out_json,
    )

    assert scorecard.mode == "agent"
    assert scorecard.kernel == "occt"
    assert scorecard.model_name == "golden_oracle"
    assert scorecard.total_cases == 3
    assert scorecard.passed_cases == 3
    assert scorecard.pass_rate == pytest.approx(1.0)
    assert scorecard.pass_at_1 == pytest.approx(1.0)
    assert scorecard.sweep_pass_rate == pytest.approx(1.0)
    assert scorecard.mean_visual_score == pytest.approx(1.0)
    assert scorecard.revision_locality_rate == pytest.approx(1.0)
    assert scorecard.median_iterations == pytest.approx(1.0)
    assert scorecard.total_tokens > 0
    assert scorecard.p50_ms > 0.0
    assert scorecard.p95_ms >= scorecard.p50_ms
    assert set(scorecard.tier_breakdown.keys()) == {"tier_1", "tier_3", "tier_4"}

    by_id = {r.case_id: r for r in scorecard.results}
    assert by_id["t4_gearbox_revision"].diff_lines is not None
    assert 0 < by_id["t4_gearbox_revision"].diff_lines < 60
    assert all(r.passed and r.build_ok for r in scorecard.results)

    assert out_json.is_file()
    restored = AgentScorecard.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert restored.pass_rate == pytest.approx(1.0)

    md = format_scorecard_markdown(scorecard)
    assert "# Agent Eval Scorecard" in md
    assert "`t1_l_bracket`" in md
    assert "`t3_spur_gearbox`" in md
    assert "`t4_gearbox_revision`" in md
    assert "Revision Locality" in md


def test_run_agent_eval_handles_failing_scripted_client():
    """Agent eval records failures cleanly when the LLM cannot produce valid code."""
    broken_llm = ScriptedLLMClient(
        revisions=["```python\nraise RuntimeError('broken model')\n```"],
        model="broken-scripted",
    )
    scorecard = run_agent_eval(
        kernel="occt",
        case_ids=["t1_l_bracket"],
        llm_client=broken_llm,
        use_golden_oracle=False,
        max_iterations=1,
    )
    assert scorecard.total_cases == 1
    assert scorecard.passed_cases == 0
    assert scorecard.pass_rate == 0.0
    assert scorecard.model_name == "broken-scripted"
    res = scorecard.results[0]
    assert res.passed is False
    assert res.build_ok is False
    assert res.error


def test_diff_scorecards_reports_newly_passed_regressions_and_delta():
    """Verify diff_scorecards accurately computes newly_passed, regressions, and delta."""

    def _make_scorecard(outcomes: dict[str, bool]) -> AgentScorecard:
        results = [
            CaseEvalResult(
                case_id=cid,
                tier=1,
                kernel="occt",
                passed=ok,
                build_ok=ok,
                gates_passed=6 if ok else 0,
                gates_total=6,
                gates=[],
                sweep_passed=ok,
                visual_score=1.0 if ok else 0.0,
            )
            for cid, ok in outcomes.items()
        ]
        passed_n = sum(1 for ok in outcomes.values() if ok)
        rate = passed_n / len(outcomes)
        return AgentScorecard(
            kernel="occt",
            model_name="test-model",
            timestamp="2026-01-01T00:00:00+00:00",
            total_cases=len(outcomes),
            passed_cases=passed_n,
            pass_rate=rate,
            pass_at_1=rate,
            sweep_pass_rate=rate,
            mean_visual_score=rate,
            median_iterations=1.0,
            total_tokens=100,
            p50_ms=10.0,
            p95_ms=20.0,
            tier_breakdown={},
            results=results,
        )

    baseline = _make_scorecard(
        {
            "t1_l_bracket": True,
            "t1_clevis": True,
            "t1_pipe_flange": False,
            "t1_motor_mount": False,
        }
    )
    current = _make_scorecard(
        {
            "t1_l_bracket": True,
            "t1_clevis": False,
            "t1_pipe_flange": True,
            "t1_motor_mount": True,
        }
    )

    diff = diff_scorecards(baseline, current)
    assert diff.baseline_pass_rate == pytest.approx(0.5)
    assert diff.current_pass_rate == pytest.approx(0.75)
    assert diff.delta_pass_rate == pytest.approx(0.25)
    assert diff.newly_passed == ["t1_motor_mount", "t1_pipe_flange"]
    assert diff.regressions == ["t1_clevis"]

    # Identical scorecards yield zero delta and empty lists
    same_diff = diff_scorecards(baseline, baseline)
    assert same_diff.delta_pass_rate == pytest.approx(0.0)
    assert same_diff.newly_passed == []
    assert same_diff.regressions == []
