"""Tests for evals/schema.py and evals/runner.py (Agent & Kernel eval modes)."""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

from cad.agent.llm import ScriptedLLMClient, VisualCritique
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
    """Verify discover_cases() finds all 21 cases (6 + 5 + 5 + 5) and filters cleanly."""
    all_cases = discover_cases()
    assert len(all_cases) == 21

    tier_counts = {
        t: len([c for c in all_cases if c.tier == t]) for t in (1, 2, 3, 4)
    }
    assert tier_counts == {1: 6, 2: 5, 3: 5, 4: 5}

    t1 = discover_cases(tiers=[1])
    assert len(t1) == 6
    assert all(c.tier == 1 for c in t1)

    t3_t4 = discover_cases(tiers=[3, 4])
    assert len(t3_t4) == 10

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


def test_run_agent_eval_golden_oracle_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Run full AgentLoop + checks.py + rubric.yaml pipeline offline with golden oracle."""
    monkeypatch.delenv("CAD_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CAD_LLM_BASE_URL", raising=False)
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


def test_independent_visual_rubric(monkeypatch: pytest.MonkeyPatch):
    """Independent visual judge grades rubric checks in a fresh process after loop approval."""
    bracket_case = discover_cases(case_ids=["t1_l_bracket"])[0]
    golden_src = (bracket_case.path / "golden_model.py").read_text(encoding="utf-8")
    fenced_golden = f"```python\n{golden_src.rstrip()}\n```\n"
    rubric_raw = yaml.safe_load(
        (bracket_case.path / "rubric.yaml").read_text(encoding="utf-8")
    )
    required_checks = [
        check for check in rubric_raw["checks"] if check.get("required", True)
    ]
    assert any(c["id"] == "web" for c in required_checks)

    def _make_approving_agent() -> ScriptedLLMClient:
        return ScriptedLLMClient(
            revisions=[fenced_golden],
            visual_critiques=[
                VisualCritique(
                    passed=True,
                    summary="In-loop agent critic approved the bracket render.",
                    defects=[],
                )
            ],
            model="self-approving-scripted",
        )

    recorded_requests: list[dict[str, Any]] = []
    verdict_box: dict[str, Any] = {}

    class _FakeVLMHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            parsed_body = json.loads(raw_body)
            recorded_requests.append(
                {
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "body": parsed_body,
                }
            )
            response_payload = {
                "id": "chatcmpl-fake-judge",
                "model": parsed_body.get("model", "fake-vlm-judge"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(verdict_box["payload"]),
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
            encoded = json.dumps(response_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeVLMHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.setenv("CAD_LLM_BASE_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv("CAD_LLM_API_KEY", "sk-independent-judge")
        monkeypatch.setenv("CAD_VLM_MODEL", "fake-vlm-judge")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
        monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        # 1. Judge rejects the required center web even though the scripted agent self-approved
        verdict_box["payload"] = {
            "passed": False,
            "summary": "Required check 'web' failed: missing triangular center web.",
            "defects": ["web: no triangular center web bracing both legs"],
            "suggested_custom_view": None,
        }
        reject_agent = _make_approving_agent()
        reject_scorecard = run_agent_eval(
            kernel="occt",
            case_ids=["t1_l_bracket"],
            llm_client=reject_agent,
            use_golden_oracle=False,
            max_iterations=2,
        )

        assert len(reject_agent.critique_calls) == 1
        assert len(recorded_requests) == 1
        req = recorded_requests[0]
        assert req["path"] == "/v1/chat/completions"
        assert req["authorization"] == "Bearer sk-independent-judge"
        assert req["body"]["model"] == "fake-vlm-judge"

        user_msg = next(
            m for m in req["body"]["messages"] if m.get("role") == "user"
        )
        content_parts = user_msg["content"]
        text_parts = [
            part["text"] for part in content_parts if part.get("type") == "text"
        ]
        prompt_text = "\n".join(text_parts)
        for check in required_checks:
            assert check["id"] in prompt_text
            assert check["question"] in prompt_text

        image_parts = [
            part["image_url"]["url"]
            for part in content_parts
            if part.get("type") == "image_url"
        ]
        assert len(image_parts) == 1
        assert image_parts[0].startswith("data:image/png;base64,")
        png_bytes = base64.b64decode(image_parts[0].split(",", 1)[1])
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(png_bytes) > 1000

        reject_res = reject_scorecard.results[0]
        assert reject_res.build_ok is True
        assert reject_res.gates_total > 0
        assert reject_res.gates_passed == reject_res.gates_total
        assert reject_res.passed is False
        assert reject_res.visual_score is not None
        assert reject_res.visual_score < 1.0
        assert reject_scorecard.passed_cases == 0
        assert reject_scorecard.pass_rate == 0.0
        assert reject_scorecard.mean_visual_score < 1.0
        assert reject_res.error is not None
        assert "web" in reject_res.error.lower()

        # 2. Judge approves all required checks -> case passes with visual_score == 1.0
        recorded_requests.clear()
        verdict_box["payload"] = {
            "passed": True,
            "summary": "All required checks (angle, web, seats) verified.",
            "defects": [],
            "suggested_custom_view": None,
        }
        approve_scorecard = run_agent_eval(
            kernel="occt",
            case_ids=["t1_l_bracket"],
            llm_client=_make_approving_agent(),
            use_golden_oracle=False,
            max_iterations=2,
        )

        assert len(recorded_requests) == 1
        approve_res = approve_scorecard.results[0]
        assert approve_res.passed is True
        assert approve_res.visual_score == pytest.approx(1.0)
        assert approve_res.error is None
        assert approve_scorecard.passed_cases == 1
        assert approve_scorecard.pass_rate == pytest.approx(1.0)
        assert approve_scorecard.mean_visual_score == pytest.approx(1.0)

        # 3. Missing judge credentials fails as a case error without falling back to heuristic
        recorded_requests.clear()
        monkeypatch.delenv("CAD_LLM_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        missing_creds_scorecard = run_agent_eval(
            kernel="occt",
            case_ids=["t1_l_bracket"],
            llm_client=_make_approving_agent(),
            use_golden_oracle=False,
            max_iterations=2,
        )

        assert len(recorded_requests) == 0
        missing_res = missing_creds_scorecard.results[0]
        assert missing_res.build_ok is True
        assert missing_res.passed is False
        assert missing_res.visual_score == pytest.approx(0.0)
        assert missing_creds_scorecard.passed_cases == 0
        assert missing_creds_scorecard.mean_visual_score == pytest.approx(0.0)
        assert missing_res.error is not None
        assert (
            "CAD_LLM_API_KEY" in missing_res.error
            or "OPENAI_API_KEY" in missing_res.error
            or "unavailable" in missing_res.error.lower()
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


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
