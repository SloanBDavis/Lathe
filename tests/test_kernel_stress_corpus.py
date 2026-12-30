import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from evals.stress import STRESS_CASES, StressScorecard, run_stress_eval

MANIFEST = json.loads((Path(__file__).parents[1] / "evals/stress/v2.json").read_text())
SPECS = {s.case_id: s for s in STRESS_CASES}


def test_inventory():
    assert len(SPECS) == len(STRESS_CASES)
    assert list(SPECS) == list(MANIFEST)
    assert all(
        s.oracle_version == 2 and s.required_operation and s.tolerance_mm > 0
        for s in STRESS_CASES
    )
    counts = Counter(s.category for s in STRESS_CASES if s.kind == "positive")
    assert counts == Counter(
        hard_booleans=17,
        fillets_chamfers=16,
        shells_offsets=13,
        sweeps_lofts=11,
        healing_repair=9,
        large_assemblies=6,
    )
    assert {s.case_id for s in STRESS_CASES if s.kind == "negative_control"} == {
        "tangent_sphere_box",
        "tangent_cylinders",
    }


@pytest.fixture(scope="module")
def baseline():
    return run_stress_eval(kernels=("occt",))


def test_full_baseline(baseline, record_property):
    (summary,) = baseline.summaries
    record_property("occt_pass_rate", summary.pass_rate)
    assert baseline.corpus_version == 2
    assert summary.available and summary.total == 72
    assert summary.negative_passed == summary.negative_total == 2
    assert summary.negative_pass_rate == 1
    assert len(summary.categories) == 6
    assert summary.pass_rate == summary.passed / summary.total >= 57 / 72
    for r in baseline.results:
        assert r.elapsed_ms > 0
        assert r.status in ("pass", "fail")
        assert not r.details.get("cleanup_errors")
        if r.kind == "negative_control":
            if (
                r.case_id == "tangent_cylinders"
                and r.details["rejection"]["code"] == "BOOLEAN_FAILED"
            ):
                from evals.stress.runner import proven_tangent_contact

                assert r.passed and proven_tangent_contact(r.details)
            else:
                assert (
                    r.passed and r.details["rejection"]["code"] == MANIFEST[r.case_id]
                )
            continue
        if r.passed:
            assert r.valid_manifold
        elif (
            r.case_id in ("kissing_cross_bores", "sewn_casting")
            and r.error_code == "BOOLEAN_FAILED"
        ):
            # The kernel now rejects these invalid cuts before downstream validation.
            kernel = r.details["kernel_details"]
            assert kernel["op"] == "cut"
            evidence = kernel["contact_evidence"]
            assert evidence["solid_count"] == 1
            assert evidence["max_edge_face_uses"] == (
                3 if r.case_id == "kissing_cross_bores" else 4
            )
        else:
            assert (
                r.error_code and r.error_code == MANIFEST[r.case_id] and r.error_message
            )


def test_deterministic_categories(baseline):
    categories = ("hard_booleans", "fillets_chamfers", "healing_repair")
    card = run_stress_eval(kernels=("occt",), categories=categories)
    assert StressScorecard.model_validate_json(card.model_dump_json()) == card

    def outcomes(rows):
        return [
            (r.case_id, r.status, r.valid_manifold, r.error_code, r.fallback_count)
            for r in rows
            if r.category in categories
        ]

    assert outcomes(card.results) == outcomes(baseline.results)
    original = {r.case_id: r for r in baseline.results}
    for r in card.results:
        prev = original[r.case_id]
        if "verified_volume_mm3" in r.details:
            assert r.details["verified_volume_mm3"] == pytest.approx(
                prev.details["verified_volume_mm3"], rel=1e-11
            )
        assert r.details.get("sections") == prev.details.get("sections")
        for a, b in zip(
            r.details.get("measurements", []),
            prev.details.get("measurements", []),
            strict=True,
        ):
            assert a["actual"] == pytest.approx(b["actual"], abs=b["tolerance"])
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
    spec = SPECS["collapsing_offset"]
    result = runner._evaluate(spec, "occt", disable_recovery=True)
    assert not result.passed and result.error_code == "SHELL_FAILED"
    assert result.fallbacks == [event] and result.fallback_count == 1


@pytest.mark.parametrize("probe", [True, False])
@pytest.mark.parametrize("sleep", [True, False])
def test_worker_failure_then_success(monkeypatch, probe, sleep):
    from evals.stress import runner

    run = subprocess.run

    def inject(cmd, **kwargs):
        code = "import time; time.sleep(30)" if sleep else "import os; os._exit(17)"
        return run([*cmd[:2], code], **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", inject)
        row = runner._isolated(
            STRESS_CASES[0], "occt", 0.25 if sleep else 5, probe=probe
        )
    assert row.error_code == ("TIMEOUT" if sleep else "WORKER_EXIT")
    assert runner._isolated(STRESS_CASES[0], "occt", 30).passed


def test_failed_probe():
    card = run_stress_eval(kernels=["missing", "occt"], case_ids=["coplanar_cut"])
    assert not card.summaries[0].available
    assert card.results[0].error_code == "KERNEL_UNAVAILABLE"
    assert card.results[1].passed


def test_cleanup(monkeypatch):
    from evals.stress import runner

    def broken():
        raise RuntimeError("secondary")

    k = runner.get_kernel("occt")
    monkeypatch.setattr(k, "fallbacks", broken, raising=False)
    monkeypatch.setattr(k, "close", broken)
    monkeypatch.setattr(runner, "get_kernel", lambda name: k)
    r = runner._evaluate(SPECS["collapsing_offset"], "occt", disable_recovery=True)
    assert r.error_code == "SHELL_FAILED"
    assert len(r.details["cleanup_errors"]) == 2


@pytest.mark.parametrize(
    "label,token", [("case_ids", "coplanar_cut"), ("categories", "hard_booleans")]
)
def test_filters(label, token):
    for other in ("typo", token):
        with pytest.raises(ValueError, match=other):
            run_stress_eval(**{label: [token, other]})


def test_diff(baseline):
    from evals.stress import diff_stress_scorecards

    a, b = baseline.results[:2]
    diff = diff_stress_scorecards(
        baseline.model_copy(update={"results": [a]}),
        baseline.model_copy(update={"results": [b]}),
    )
    assert "Missing from current: occt/coplanar_union" in diff
    assert "Missing from baseline: occt/coplanar_cut" in diff


@pytest.mark.parametrize(
    "case",
    [
        "mixed_vertex",
        "embossed_fillet",
        "ribbed_housing",
        "hybrid_roundtrip",
        "seam_fillet",
    ],
)
def test_noop_substitutions(case):
    from cad.dsl import Part, Sketch
    from evals.stress import cases, runner

    builds = {
        "mixed_vertex": lambda: Part.box(20, 10, 10).cut(
            Part.box(10, 10, 5).translate(10, 0, 5)
        ),
        "embossed_fillet": lambda: Part.cylinder(10, 20).emboss_cylinder(
            Sketch().rect(6, 6, (0, 10)), 10, 2
        ),
        "ribbed_housing": cases._cast,
        "hybrid_roundtrip": cases.filleted_shell,
        "seam_fillet": cases._boss,
    }
    r = runner._evaluate(
        SPECS[case].model_copy(
            update={"build": builds[case], "volume_range": (1, 10000)}
        ),
        "occt",
    )
    assert r.valid_manifold and r.error_code == "INVARIANT_FAILED"


def test_negative_contract():
    from cad.dsl import KernelError, Part
    from evals.stress import runner

    def unrelated():
        raise KernelError("BOOLEAN_FAILED", "boolean", "unrelated")

    for case in ("tangent_cylinders", "tangent_sphere_box"):
        for build in (unrelated, lambda: Part.box(1, 1, 1)):
            assert not runner._evaluate(
                SPECS[case].model_copy(update={"build": build}), "occt"
            ).passed


def test_inward_shell_fails():
    from evals.stress import runner

    r = runner._evaluate(SPECS["outward_shell"], "manifold")
    assert r.error_code == "INVARIANT_FAILED" and r.valid_manifold


def test_pierced_cube():
    from manifold3d import Manifold

    from cad.kernel import get_kernel

    k = get_kernel("manifold")
    cube = Manifold.cube((10, 10, 10))
    assert k.validate(k._store(cube)).valid
    warped = cube.warp(lambda v: (3, 4, -1) if min(v) > 9 else v)
    report = k.validate(k._store(warped))
    assert not report.valid and "pierces" in str(report.issues)
    k.close()


@pytest.mark.parametrize("mass", [0, -1, float("inf"), float("nan")])
def test_invalid_per_body_mass(monkeypatch, mass):
    from types import SimpleNamespace

    from cad.dsl import Part
    from evals.stress import runner

    monkeypatch.setattr(
        Part, "mass_properties", lambda self: SimpleNamespace(volume=mass)
    )
    row = runner._evaluate(SPECS["coplanar_union"], "occt")
    assert row.error_code == "INVARIANT_FAILED" and row.details["node"] == "part"


def test_recovery_gate(baseline):
    from evals.stress.gate import WITNESSED, recovery_gate

    if baseline.summaries[0].passed != 57:
        pytest.skip("Pre-T030 calibration only")
    assert not recovery_gate(baseline, baseline)["passed"]
    candidate = baseline.model_copy(deep=True)
    event = {
        "op": "fillet",
        "reason": "first attempt failed",
        "strategy": "same radius",
        "original_params": {},
        "applied_params": {},
        "geometry_changed": False,
    }
    for row in candidate.results:
        if row.case_id in WITNESSED:
            row.passed = row.valid_manifold = True
            row.status = "pass"
            row.error_code = row.error_message = None
            row.fallbacks = [event]
            row.fallback_count = 1
    assert not recovery_gate(baseline, candidate)["passed"]
    assert recovery_gate(baseline, candidate, baseline)["passed"]
    event["geometry_changed"] = True
    assert not recovery_gate(baseline, candidate, baseline)["passed"]
    candidate.results.pop()
    with pytest.raises(ValueError, match="complete"):
        recovery_gate(baseline, candidate)


def test_validation_boundary():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing

    from cad.dsl import Part, current_context
    from evals.stress import runner

    def altered(kind):
        box = Part.box(10, 10, 10)
        kernel = current_context().kernel
        if kind == "two":
            return box.union(box.translate(20, 0, 0))
        if kind == "inverted":
            return Part(kernel._store(kernel._shapes[box.shape_id].Reversed()))
        if kind == "open":
            sew = BRepBuilderAPI_Sewing()
            for face in list(box.faces())[1:]:
                sew.Add(kernel._faces[face.id])
            sew.Perform()
            return Part(kernel._store(sew.SewedShape()))
        if kind == "cavity":
            return box.cut(Part.box(2, 2, 2).translate(4, 4, 4))
        return Part.cylinder(3, 5)

    for kind in ("two", "inverted", "open", "cavity", "seam"):
        spec = SPECS["coplanar_union"].model_copy(
            update={"build": lambda kind=kind: altered(kind), "volume_range": (1, 2500)}
        )
        row = runner._evaluate(spec, "occt")
        if kind in ("seam", "cavity"):
            assert row.passed
        else:
            assert row.error_code == "INVALID_MANIFOLD"
            assert row.details["bodies"]["part"]["issues"]


def test_recovery_witnesses(monkeypatch):
    """Independent constructions establish feasible geometry without enabling recovery."""
    from cad.dsl import Part, Plane, Sketch, Z
    from evals.stress import cases, runner
    from evals.stress.gate import WITNESSED

    def tube(r, h, offset):
        return (
            Part.cylinder(r, 10 - 2 * h)
            .translate(0, 0, h)
            .cut(Part.cylinder(18 - r, 12).translate(offset, 0, -1))
        )

    def roots():
        p = Part.box(32, 20, 5)
        for x in (10, 22.000001):
            p = p.union(Part.cylinder(5, 9).translate(x, 10, 4))
            edges = (
                p.edges()
                .circular()
                .filter(
                    lambda e, x=x: (
                        abs(e.centroid[0] - x) < 0.001
                        and abs(e.centroid[2] - 5) < 0.001
                    )
                )
            )
            p = p.fillet(edges, 1)
        return p

    def exhausted():
        tool = Part.box(26, 16, 15).translate(2, 2, 2)
        return cases._rounded_box(2.00001).cut(
            tool.fillet(tool.edges().parallel_to(Z), 0.00001)
        )

    def concave():
        body = Part.box(30, 20, 12).cut(Part.box(12, 10, 14).translate(9, 4.00001, -1))
        mask = Part.box(16, 14, 14).translate(7, 2.00001, 0)
        channel = (
            Part.box(26, 16, 12)
            .translate(2, 2, 2)
            .cut(mask.fillet(mask.edges().parallel_to(Z), 2))
        )
        return body.cut(channel)

    def rim():
        def tool(x, y, d):
            profiles = [
                Sketch(Plane.xy(z)).rect(x + 2 * k, y + 2 * k)
                for z, k in [(0, 0), (9.500001, 0), (10, d)]
            ]
            return Part.loft(profiles, ruled=True).translate(10, 5, 0)

        return tool(20, 10, -0.499999).cut(tool(18, 8, 0.499999))

    step = cases.step_copy
    monkeypatch.setattr(
        cases,
        "step_copy",
        lambda p, k: step(p, k).heal(unify_same_domain=True, fix_small_faces=False),
    )
    witnesses = {
        "collapsing_offset": lambda: tube(9.05, 0.95, 0),
        "eccentric_erosion": lambda: tube(9.01, 0.99, 0.019),
        "competing_roots": roots,
        "exhausted_round": exhausted,
        "thin_concave_return": concave,
        "paired_lip_chamfers": rim,
        "split_stock": cases.split_stock,
        "nozzle_seam": cases.nozzle_seam,
    }
    assert witnesses.keys() == WITNESSED
    for key, build in witnesses.items():
        row = runner._evaluate(SPECS[key].model_copy(update={"build": build}), "occt")
        assert row.passed, (key, row.error_message)


def test_native_cleanup_exit(monkeypatch):
    from evals.stress import runner

    run = subprocess.run

    def inject(cmd, **kwargs):
        prefix = """import os
import evals.stress.runner as runner
kernel=runner.get_kernel("occt")
kernel.close=lambda:os._exit(18)
runner.get_kernel=lambda name:kernel
"""
        return run([*cmd[:2], prefix + cmd[2], *cmd[3:]], **kwargs)

    monkeypatch.setattr(subprocess, "run", inject)
    r = runner._isolated(SPECS["collapsing_offset"], "occt", 30, disable_recovery=True)
    assert r.error_code == "SHELL_FAILED"
    assert "WORKER_EXIT" in r.details["cleanup_errors"][0]
