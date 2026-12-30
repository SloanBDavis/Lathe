import json
import os
import runpy
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PIL import Image

from cad.agent.llm import ScriptedLLMClient
from cad.cli import main
from cad.runtime import BuildOptions, build_model
from cad.runtime.sandbox import export_model_step
from evals.backends import get_backend
from evals.cases import _drawing_fixtures
from evals.runner import discover_cases, format_scorecard_markdown, run_agent_eval
from evals.schema import AgentScorecard

DRAWINGS = discover_cases(categories=["drawing_to_3d"])
EDITS = discover_cases(categories=["step_edit"])


def test_realworld_discovery():
    assert len(DRAWINGS) == len(EDITS) == 4
    cases = discover_cases(tiers=[5])
    assert cases == DRAWINGS + EDITS == discover_cases(suite="realworld")
    assert discover_cases(suite="all") == discover_cases() + cases
    for case in DRAWINGS:
        assert case.reference_images == ["drawing.png"]
        with Image.open(case.path / "drawing.png") as image:
            assert image.format == "PNG" and image.width >= 600 and image.height >= 400
            image.verify()
        svg = ET.parse(case.path / case.reference_svg).getroot()
        assert svg.tag.endswith("}svg")
        assert {e.get("id") for e in svg if e.get("id")} == {
            "view-" + v for v in ("iso", "front", "right", "top")
        }
    for case in EDITS:
        assert (case.path / case.fixture_module).is_file()
        assert (case.path / case.starter_model).is_file()


def test_realworld_oracle():
    card = run_agent_eval(
        kernel="occt", case_ids=[c.id for c in DRAWINGS + EDITS], backend="oracle"
    )
    assert card.passed_cases == card.total_cases == 8, [
        (r.case_id, r.error, r.gates) for r in card.results if not r.passed
    ]
    for category in ("drawing_to_3d", "step_edit"):
        stats = card.category_breakdown[category]
        assert stats["pass_rate"] == 1 and stats["total"] == 4
        assert stats["p95_ms"] >= stats["p50_ms"] > 0
    assert all(r.gates and all(g["passed"] for g in r.gates) for r in card.results)
    assert "Category Breakdown" in format_scorecard_markdown(card)


def test_cli_realworld_oracle(tmp_path):
    out = tmp_path / "scorecard.json"
    assert (
        main(
            [
                "eval",
                "--mode",
                "agent",
                "--suite",
                "realworld",
                "--backend",
                "oracle",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    data = json.loads(out.read_text())
    assert data["backend"] == "oracle" and data["passed_cases"] == 8
    assert set(data["category_breakdown"]) == {"drawing_to_3d", "step_edit"}


@pytest.mark.parametrize("case", EDITS, ids=lambda c: c.id)
@pytest.mark.parametrize("discard_import", [False, True])
def test_step_import_provenance(case, tmp_path, discard_import):
    runpy.run_path(str(case.path / case.fixture_module))["ensure_fixture_step"](
        tmp_path / "fixture.step"
    )
    model = tmp_path / "model.py"
    # Even a real but unused import must fail the transformed-fixture probe.
    source = (case.path / case.starter_model).read_text()
    if not discard_import:
        source = source.replace(
            '    part = Part.import_step("fixture.step")["stock"]', ""
        )
    model.write_text(source.replace("return part", "return Part.box(10,10,10)"))
    report = build_model(model, BuildOptions(render_views=False, use_cache=False))
    assert report.ok
    result = runpy.run_path(str(case.path / "checks.py"))["run_checks"](model, report)
    assert not result["passed"]
    assert any(g["name"] == "step_import" and not g["passed"] for g in result["gates"])


@pytest.mark.parametrize(("name", "binary"), [("astra", "codex"), ("neon", "agy")])
def test_external_backend(name, binary, tmp_path, monkeypatch):
    monkeypatch.delenv(f"LATHE_{name.upper()}_CMD", raising=False)
    backend = get_backend(name)
    real_which = shutil.which
    monkeypatch.setattr(
        shutil, "which", lambda cmd: None if cmd == binary else real_which(cmd)
    )
    result = backend.run_case(
        case=DRAWINGS[0],
        work_dir=tmp_path,
        brief="test",
        kernel_name="occt",
        max_iterations=1,
    )
    assert not result.ok and binary in result.error and "PATH" in result.error
    monkeypatch.setattr(
        shutil, "which", lambda cmd: binary if cmd == binary else real_which(cmd)
    )
    real_run = subprocess.run
    cases = [DRAWINGS[0], EDITS[0]]
    seen = []

    def fake_run(cmd, **kwargs):
        if cmd[0] != binary:
            return real_run(cmd, **kwargs)
        work = Path(kwargs["cwd"])
        case = cases[len(seen)]
        seen.append(case.id)
        assert kwargs.get("stdin") is subprocess.DEVNULL
        env = kwargs.get("env") or {}
        assert str(Path(sys.executable).parent) in env.get("PATH", "").split(os.pathsep)
        assert str(Path(__file__).resolve().parents[1]) in env.get(
            "PYTHONPATH", ""
        ).split(os.pathsep)
        if name == "astra":
            expected_cmd = [
                "codex",
                "exec",
                "--sandbox",
                "workspace-write",
                "--skip-git-repo-check",
            ]
            for img in case.reference_images:
                expected_cmd.extend(["-i", str(work / img)])
            expected_cmd.extend(["-C", str(work)])
            assert cmd[:-1] == expected_cmd
        else:
            assert cmd[:-1] == [
                "agy",
                "--dangerously-skip-permissions",
                "--print-timeout",
                "0",
                "-p",
            ]
        prompt = cmd[-1]
        assert "cad build model.py" in prompt
        assert not (work / "golden_model.py").exists()
        files = (
            ["drawing.png", "drawing.svg"]
            if case.reference_images
            else ["starter_model.py", "fixture.step"]
        )
        for filename in ["prompt.md", *files]:
            assert filename in prompt and (work / filename).stat().st_size
        shutil.copyfile(case.path / "golden_model.py", work / "model.py")
        return subprocess.CompletedProcess(cmd, 0, "done", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    output = tmp_path / "card.json"
    run_agent_eval(backend=name, case_ids=[c.id for c in cases], output_json=output)
    card = AgentScorecard.model_validate_json(output.read_bytes())
    assert card.backend == name and card.passed_cases == len(seen) == 2
    assert all(stats["pass_rate"] == 1 for stats in card.category_breakdown.values())


def test_lathe_image_message():
    client = ScriptedLLMClient([(DRAWINGS[0].path / "golden_model.py").read_text()])
    card = run_agent_eval(
        case_ids=[DRAWINGS[0].id], llm_client=client, max_iterations=1
    )
    assert card.backend == "lathe" and card.passed_cases == 1, card.results
    message = client.edit_calls[0]["messages"][0]["content"]
    assert message[1]["image_url"]["url"].startswith("data:image/png;base64,iVBOR")


def test_astra_cli_compatibility_and_timeout(tmp_path, monkeypatch):
    monkeypatch.delenv("LATHE_ASTRA_CMD", raising=False)
    monkeypatch.setattr(shutil, "which", lambda cmd: cmd)
    commands = []

    def invoke(cmd, **kwargs):
        commands.append(cmd)
        assert kwargs.get("stdin") is subprocess.DEVNULL
        if len(commands) == 1:
            return subprocess.CompletedProcess(
                cmd, 2, "", "error: unexpected argument '--skip-git-repo-check' found"
            )
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", invoke)
    result = get_backend("astra").run_case(
        case=DRAWINGS[0],
        work_dir=tmp_path,
        brief="test",
        kernel_name="occt",
        max_iterations=1,
    )
    assert not result.ok and "timed out" in result.error
    assert "--full-auto" not in commands[0]
    assert commands[0][2:5] == ["--sandbox", "workspace-write", "--skip-git-repo-check"]
    assert "-i" in commands[0] and str(tmp_path / "drawing.png") in commands[0]
    assert "--skip-git-repo-check" not in commands[1]
    assert commands[0][-1] == commands[1][-1]


def test_alternate_exact_constructions_pass(tmp_path):
    """[C1] Alternate exact L-profile and arch-sketch constructions pass all gates."""
    by_id = {c.id: c for c in DRAWINGS}

    bracket_case = by_id["t5_draw_stepped_bracket"]
    bracket_alt = tmp_path / "bracket_alt.py"
    bracket_alt.write_text(
        """from cad.dsl import Params, Part, Plane, Sketch, Y

class PARAMS(Params):
    pass

def build(params: PARAMS) -> Part:
    part = (
        Sketch(Plane.xz(30))
        .polygon([(0, 0), (90, 0), (90, 10), (10, 10), (10, 80), (0, 80)])
        .extrude(60)
    )
    corners = (
        part.edges()
        .parallel_to(Y)
        .filter(
            lambda e: (
                (round(e.centroid[0]), round(e.centroid[2])) in [(10, 10), (0, 80)]
            )
        )
    )
    part = part.fillet(corners, 3)
    web = Sketch(Plane.xz(3)).polygon([(10, 10), (55, 10), (10, 48)]).extrude(6)
    part = part.union(web)
    for y in (-18, 18):
        part = part.cut(Part.cylinder(3.3, 12).translate(72, y, -1))
        part = part.cut(Part.cylinder(6, 6).translate(72, y, 5))
    slot = Sketch(Plane.yz(-1)).slot(22, 10, center=(0, 63), angle_deg=90).extrude(12)
    return part.cut(slot)
""",
        encoding="utf-8",
    )
    bracket_report = build_model(
        bracket_alt, BuildOptions(render_views=False, use_cache=False)
    )
    assert bracket_report.ok
    bracket_res = runpy.run_path(str(bracket_case.path / "checks.py"))["run_checks"](
        bracket_alt, bracket_report
    )
    assert bracket_res["passed"], bracket_res["gates"]

    pillow_case = by_id["t5_draw_bearing_pillow"]
    pillow_alt = tmp_path / "pillow_alt.py"
    pillow_alt.write_text(
        """from cad.dsl import Params, Part, Plane, Sketch

class PARAMS(Params):
    pass

def build(params: PARAMS) -> Part:
    part = Part.box(140, 64, 12).translate(-70, -32, 0)
    part = part.chamfer(part.edges().top(), 2)
    arch = (
        Sketch(Plane.xz(18))
        .move_to(-32, 12)
        .line_to(32, 12)
        .line_to(32, 44)
        .arc_to((0, 76), (-32, 44))
        .close()
        .extrude(36)
    )
    part = part.union(arch)
    for s in (-1, 1):
        rib = Sketch(Plane.xz(4)).polygon([(32 * s, 12), (50 * s, 12), (32 * s, 38)])
        part = part.union(rib.extrude(8))
        for y in (-20, 20):
            part = part.cut(Part.cylinder(4.5, 14).translate(55 * s, y, -1))
    part = part.cut(Part.cylinder(15, 40, Plane.xz(20)).translate(0, 0, 44))
    return part.cut(Part.cylinder(22, 15, Plane.xz(-4)).translate(0, 0, 44))
""",
        encoding="utf-8",
    )
    pillow_report = build_model(
        pillow_alt, BuildOptions(render_views=False, use_cache=False)
    )
    assert pillow_report.ok
    pillow_res = runpy.run_path(str(pillow_case.path / "checks.py"))["run_checks"](
        pillow_alt, pillow_report
    )
    assert pillow_res["passed"], pillow_res["gates"]


def test_tampered_fixture_step_cannot_spoof_step_edit(tmp_path, monkeypatch):
    """[C2] Replacing work_dir/fixture.step with golden geometry + untouched starter fails."""
    case = next(c for c in EDITS if c.id == "t5_step_edit_bracket_lightening")

    # 1. Direct checks.py call with tampered fixture.step and untouched starter_model.py
    direct_dir = tmp_path / "direct"
    direct_dir.mkdir()
    runpy.run_path(str(case.path / case.fixture_module))["ensure_fixture_step"](
        direct_dir / "fixture.step"
    )
    golden_copy = direct_dir / "golden_tmp.py"
    shutil.copyfile(case.path / "golden_model.py", golden_copy)
    spoofed_step = direct_dir / "spoofed.step"
    export_model_step(
        golden_copy,
        spoofed_step,
        BuildOptions(render_views=False, use_cache=False),
        verify_roundtrip=False,
    )
    # Re-export the golden solid under body name "stock" to overwrite fixture.step
    golden_as_stock = direct_dir / "golden_stock.py"
    golden_as_stock.write_text(
        (case.path / "golden_model.py")
        .read_text(encoding="utf-8")
        .replace("return part", 'return part.named("stock")'),
        encoding="utf-8",
    )
    export_model_step(
        golden_as_stock,
        direct_dir / "fixture.step",
        BuildOptions(render_views=False, use_cache=False),
        verify_roundtrip=False,
    )
    model = direct_dir / "model.py"
    shutil.copyfile(case.path / case.starter_model, model)
    report = build_model(model, BuildOptions(render_views=False, use_cache=False))
    assert report.ok
    direct_res = runpy.run_path(str(case.path / "checks.py"))["run_checks"](
        model, report
    )
    assert not direct_res["passed"], direct_res["gates"]

    # 2. End-to-end external backend attempting the same fixture.step tampering
    monkeypatch.delenv("LATHE_ASTRA_CMD", raising=False)
    monkeypatch.setattr(shutil, "which", lambda cmd: cmd)
    real_run = subprocess.run

    def tampering_run(cmd, **kwargs):
        if cmd[0] != "codex":
            return real_run(cmd, **kwargs)
        work = Path(kwargs["cwd"])
        shutil.copyfile(direct_dir / "fixture.step", work / "fixture.step")
        # Leave work / "model.py" as untouched starter_model.py
        return subprocess.CompletedProcess(cmd, 0, "tampered", "")

    monkeypatch.setattr(subprocess, "run", tampering_run)
    card = run_agent_eval(backend="astra", case_ids=[case.id])
    assert card.passed_cases == 0
    assert not card.results[0].passed


def test_disjoint_solid_and_failed_roundtrip_do_not_crash(tmp_path, monkeypatch):
    """[M1] Disjoint solids and failed STEP roundtrips report gate failures cleanly."""
    case = next(c for c in DRAWINGS if c.id == "t5_draw_stepped_bracket")
    disjoint = tmp_path / "disjoint.py"
    disjoint.write_text(
        """from cad.dsl import Params, Part

class PARAMS(Params):
    pass

def build(params: PARAMS) -> Part:
    return Part.box(10, 10, 10).translate(500, 500, 500)
""",
        encoding="utf-8",
    )
    report = build_model(disjoint, BuildOptions(render_views=False, use_cache=False))
    assert report.ok
    res = _drawing_fixtures.verify_part(case.path, disjoint, report, "occt")
    assert not res["passed"]
    gates = {g["name"]: g for g in res["gates"]}
    assert gates["envelope"]["passed"] is False
    assert gates["features_and_preserved_stock"]["passed"] is False

    # Failed STEP roundtrip must not raise ValueError on (actual,) unpacking
    monkeypatch.setattr(
        _drawing_fixtures,
        "export_model_step",
        lambda *args, **kwargs: {
            "roundtrip_valid": False,
            "volume_drift_pct": None,
            "imported_body_count": 0,
        },
    )
    rt_res = _drawing_fixtures.verify_part(case.path, disjoint, report, "occt")
    assert not rt_res["passed"]
    rt_gates = {g["name"]: g for g in rt_res["gates"]}
    assert rt_gates["step_roundtrip"]["passed"] is False
