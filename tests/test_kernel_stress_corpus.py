import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from evals.stress import STRESS_CASES, StressScorecard, run_stress_eval


def test_inventory():
    ids = {s.case_id for s in STRESS_CASES}
    assert len(ids) == len(STRESS_CASES) == 54
    counts = Counter(s.category for s in STRESS_CASES)
    assert counts >= Counter(
        hard_booleans=12,
        fillets_chamfers=10,
        shells_offsets=8,
        sweeps_lofts=8,
        healing_repair=6,
        large_assemblies=6,
    )


@pytest.fixture(scope="module")
def baseline():
    return run_stress_eval(kernels=("occt",))


def test_full_baseline(baseline, record_property):
    (summary,) = baseline.summaries
    record_property("occt_pass_rate", summary.pass_rate)
    assert summary.available and summary.total == len(STRESS_CASES)
    assert len(summary.categories) == 6
    assert summary.pass_rate == summary.passed / summary.total > 0
    for r in baseline.results:
        assert r.elapsed_ms > 0
        assert r.status in ("pass", "fail")
        assert r.error_code not in ("WORKER_EXIT", "WORKER_ERROR", "INVARIANT_FAILED")
        if r.passed:
            assert r.valid_manifold
        else:
            assert r.error_code and r.error_message


def test_deterministic_categories(baseline):
    categories = ("hard_booleans", "fillets_chamfers")
    card = run_stress_eval(kernels=("occt",), categories=categories)
    assert StressScorecard.model_validate_json(card.model_dump_json()) == card

    def outcomes(rows):
        return [
            (r.case_id, r.status, r.valid_manifold, r.error_code, r.fallback_count)
            for r in rows
            if r.category in categories
        ]

    assert outcomes(card.results) == outcomes(baseline.results)
    (summary,) = card.summaries
    assert set(summary.categories) == set(categories)
    assert summary.error_codes == Counter(
        r.error_code for r in card.results if r.error_code
    )
    assert summary.fallback_count == sum(len(r.fallbacks) for r in card.results)
    for row in (summary, *summary.categories.values()):
        assert 0 < row.p50_ms <= row.p95_ms
        assert row.total == row.passed + row.failed + row.unsupported


def test_unsupported():
    card = run_stress_eval(
        kernels=("occt", "manifold"), case_ids=("coplanar_cut", "variable_fillet")
    )
    assert len(card.results) == 4
    occt, manifold = card.summaries
    assert occt.passed == 2
    assert manifold.unsupported == 1 and manifold.failed == 0
    assert manifold.pass_rate == 0.5 and manifold.supported_pass_rate == 1
    (unsupported,) = [r for r in card.results if r.status == "unsupported"]
    assert unsupported.error_code == "UNSUPPORTED_OP" and not unsupported.passed


def test_timeout():
    card = run_stress_eval(case_ids=("coplanar_cut",), timeout_s=0.0001)
    (result,) = card.results
    assert result.status == "timeout" and result.error_code == "TIMEOUT"
    assert card.summaries[0].failed == 1


def test_cli(tmp_path):
    baseline = tmp_path / "baseline.json"
    for flags, path in [
        (["--stress"], baseline),
        (["--suite", "stress", "--baseline", str(baseline)], tmp_path / "second.json"),
    ]:
        proc = subprocess.run(
            [
                str(Path(sys.executable).with_name("cad")),
                "eval",
                *flags,
                "--kernels",
                "occt",
                "--category",
                "hard_booleans,fillets_chamfers",
                "--cases",
                "coplanar_union,coplanar_cut",
                "--output",
                str(path),
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=90,
        )
        assert proc.returncode == 0, proc.stderr
        assert "Overall" in proc.stdout and "hard_booleans" in proc.stdout
        if path != baseline:
            assert "Stress changes" in proc.stdout
        card = StressScorecard.model_validate_json(path.read_bytes())
        assert len(card.results) == 2 and all(r.passed for r in card.results)


def test_fallbacks_on_failure(monkeypatch):
    from evals.stress import runner

    kernel = runner.get_kernel("occt")
    event = {"op": "boolean", "attempt": 2}
    monkeypatch.setattr(kernel, "fallbacks", lambda: [event], raising=False)
    monkeypatch.setattr(runner, "get_kernel", lambda name: kernel)
    spec = next(c for c in STRESS_CASES if c.case_id == "tangent_sphere_box")
    result = runner._evaluate(spec, "occt")
    assert not result.passed and result.error_code
    assert result.fallbacks == [event] and result.fallback_count == 1


def test_native_worker_exit(monkeypatch):
    def crash(*args, **kwargs):
        return subprocess.CompletedProcess(args, -11, stderr=b"native failure")

    monkeypatch.setattr(subprocess, "run", crash)
    card = run_stress_eval(case_ids=("coplanar_union", "coplanar_cut"))
    assert card.summaries[0].error_codes == {"WORKER_EXIT": 2}
    assert all(r.status == "fail" and "-11" in r.error_message for r in card.results)
