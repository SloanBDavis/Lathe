import json
import runpy
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PIL import Image

from cad.agent.llm import ScriptedLLMClient
from cad.cli import main
from cad.runtime import BuildOptions, build_model
from evals.backends import get_backend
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
        assert cmd[:-1] == (
            ["codex", "exec", "--full-auto", "-C", str(work)]
            if name == "astra"
            else ["agy", "-p"]
        )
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
        if len(commands) == 1:
            return subprocess.CompletedProcess(
                cmd, 2, "", "error: unexpected argument '--full-auto' found"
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
    assert commands[1][2:5] == ["--sandbox", "workspace-write", "--skip-git-repo-check"]
    assert commands[0][-1] == commands[1][-1]
