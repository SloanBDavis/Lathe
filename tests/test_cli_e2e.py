"""End-to-end integration tests for the unified `cad` CLI and human-in-the-loop server."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters, stdio_client
from PIL import Image

from cad.agent.llm import ScriptedLLMClient
from cad.agent.tools import CadToolset
from cad.cli import main as cli_main
from cad.runtime.models import BuildReport, PickMap, SelectionContext
from cad.server.app import create_app
from evals.schema import (
    AgentScorecard,
    CaseEvalResult,
    KernelBackendSummary,
    KernelComparisonScorecard,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FLANGE_GOLDEN = REPO_ROOT / "evals" / "cases" / "t1_pipe_flange" / "golden_model.py"
VIEWER_DIST = REPO_ROOT / "viewer" / "dist"

ASSEMBLY_MODEL = """\
from cad.dsl import Assembly, Param, Params, Part, feature


class PARAMS(Params):
    bore_radius = Param(4.0, min=2.0, max=6.0, unit="mm")
    pin_radius = Param(2.5, min=1.5, max=4.0, unit="mm")


def build(p: PARAMS) -> Assembly:
    with feature("Flange body"):
        flange = Part.cylinder(15.0, 8.0).cut(Part.cylinder(p.bore_radius, 8.0))
    with feature("Guide pin"):
        pin = Part.cylinder(p.pin_radius, 12.0).translate(22.0, 0.0, 0.0)
    return Assembly().add("flange", flange).add("pin", pin)
"""


def _cad_command(*args: str) -> list[str]:
    cad_bin = Path(sys.executable).parent / "cad"
    if cad_bin.is_file():
        return [str(cad_bin), *args]
    return [sys.executable, "-m", "cad.cli", *args]


def _run_cad(
    *args: str, cwd: Path | None = None, timeout: float = 180.0
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _cad_command(*args),
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _ensure_viewer_dist() -> Path:
    index_html = VIEWER_DIST / "index.html"
    if not index_html.is_file():
        proc = subprocess.run(
            ["pnpm", "--dir", str(REPO_ROOT / "viewer"), "build"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, (
            f"viewer build failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        )
    assert index_html.is_file()
    return VIEWER_DIST


def test_cli_help_lists_all_subcommands() -> None:
    proc = _run_cad("--help")
    assert proc.returncode == 0, proc.stderr
    for subcmd in (
        "build",
        "inspect",
        "measure",
        "render",
        "export-step",
        "mcp",
        "serve",
        "agent",
        "eval",
    ):
        assert subcmd in proc.stdout


def test_cli_build_occt_and_manifold_same_model(tmp_path: Path) -> None:
    model_path = tmp_path / "model.py"
    shutil.copyfile(FLANGE_GOLDEN, model_path)

    # 1. Build with OCCT + sweep + JSON
    occt_proc = _run_cad(
        "build", str(model_path), "--kernel", "occt", "--sweep", "--json"
    )
    assert occt_proc.returncode == 0, occt_proc.stderr
    occt_report = BuildReport.model_validate_json(occt_proc.stdout)
    assert occt_report.ok is True
    assert occt_report.kernel == "occt"
    assert occt_report.stage_reached == 3
    assert occt_report.sweep is not None
    assert occt_report.sweep.ran is True
    assert occt_report.sweep.passed is True
    assert len(occt_report.bodies) == 1
    occt_sheet = Path(occt_report.artifacts["contact_sheet"])
    assert occt_sheet.is_file()
    with Image.open(occt_sheet) as img:
        assert img.format == "PNG"
        assert img.width >= 600 and img.height >= 400

    # 2. Build the exact same unmodified model.py with Manifold + JSON
    mf_proc = _run_cad(
        "build", str(model_path), "--kernel", "manifold", "--json"
    )
    assert mf_proc.returncode == 0, mf_proc.stderr
    mf_report = BuildReport.model_validate_json(mf_proc.stdout)
    assert mf_report.ok is True
    assert mf_report.kernel == "manifold"
    assert mf_report.stage_reached == 3
    assert len(mf_report.bodies) == 1
    mf_sheet = Path(mf_report.artifacts["contact_sheet"])
    assert mf_sheet.is_file()
    with Image.open(mf_sheet) as img:
        assert img.format == "PNG"
        assert img.width >= 600 and img.height >= 400

    # Both kernels agree on solid volume within tessellation tolerance
    assert mf_report.bodies[0].volume == pytest.approx(
        occt_report.bodies[0].volume, rel=0.02
    )

    # 3. Human-readable summary + --param override works cleanly
    override_proc = _run_cad(
        "build",
        str(model_path),
        "--kernel",
        "occt",
        "--param",
        "bore_diameter=24",
        "--no-render",
    )
    assert override_proc.returncode == 0, override_proc.stderr
    assert "Status: OK" in override_proc.stdout
    assert "Bodies (1):" in override_proc.stdout

    # 4. Broken model exits with code 1
    broken = tmp_path / "broken.py"
    broken.write_text("raise RuntimeError('intentional failure')\n", encoding="utf-8")
    fail_proc = _run_cad("build", str(broken), "--no-render")
    assert fail_proc.returncode == 1


def test_cli_inspect_measure_render_and_export_step(tmp_path: Path) -> None:
    model_path = tmp_path / "assembly_model.py"
    model_path.write_text(ASSEMBLY_MODEL, encoding="utf-8")

    # 1. cad inspect (faces)
    inspect_faces = _run_cad(
        "inspect",
        str(model_path),
        "--body",
        "flange",
        "--kind",
        "face",
        "--geom-type",
        "cylinder",
        "--radius",
        "4.0",
        "--limit",
        "20",
        "--kernel",
        "occt",
    )
    assert inspect_faces.returncode == 0, inspect_faces.stderr
    face_data = json.loads(inspect_faces.stdout)
    assert face_data["body"] == "flange"
    assert face_data["kind"] == "face"
    assert face_data["count"] == 1
    bore_face = face_data["entities"][0]
    assert bore_face["geom_type"] == "cylinder"
    assert bore_face["radius"] == pytest.approx(4.0, abs=1e-4)
    assert bore_face["provenance"] and "assembly_model.py:" in bore_face["provenance"]

    # 2. cad inspect (edges)
    inspect_edges = _run_cad(
        "inspect",
        str(model_path),
        "--body",
        "flange",
        "--kind",
        "edge",
        "--geom-type",
        "circle",
        "--limit",
        "10",
    )
    assert inspect_edges.returncode == 0, inspect_edges.stderr
    edge_data = json.loads(inspect_edges.stdout)
    assert edge_data["kind"] == "edge"
    assert edge_data["count"] >= 2

    # 3. cad measure (mass properties + pairwise min_distance + interference)
    measure_proc = _run_cad(
        "measure",
        str(model_path),
        "--body-a",
        "flange",
        "--body-b",
        "pin",
        "--kernel",
        "occt",
    )
    assert measure_proc.returncode == 0, measure_proc.stderr
    measured = json.loads(measure_proc.stdout)
    expected_flange_vol = math.pi * (15.0**2 - 4.0**2) * 8.0
    assert measured["mass_properties"]["volume"] == pytest.approx(
        expected_flange_vol, rel=1e-4
    )
    # Flange outer R=15 at x=0, pin R=2.5 at x=22 => clearance = 22 - 15 - 2.5 = 4.5 mm
    assert measured["min_distance"]["distance"] == pytest.approx(4.5, abs=1e-3)
    assert measured["interference"] is None

    # 4. cad render with preset, section-z, and highlight
    out_png = tmp_path / "custom_view.png"
    render_proc = _run_cad(
        "render",
        str(model_path),
        "--output",
        str(out_png),
        "--preset",
        "iso",
        "--section-z",
        "4.0",
        "--highlight",
        f"flange:{bore_face['id']}",
        "--kernel",
        "occt",
    )
    assert render_proc.returncode == 0, render_proc.stderr
    rendered_path = Path(render_proc.stdout.strip())
    assert rendered_path == out_png.resolve()
    assert rendered_path.is_file()
    with Image.open(rendered_path) as img:
        assert img.format == "PNG"
        assert img.width > 0 and img.height > 0
        img.verify()

    # 5. cad export-step with roundtrip verification
    out_step = tmp_path / "assembly.step"
    export_proc = _run_cad(
        "export-step",
        str(model_path),
        "--output",
        str(out_step),
        "--kernel",
        "occt",
    )
    assert export_proc.returncode == 0, export_proc.stderr
    export_data = json.loads(export_proc.stdout)
    assert export_data["ok"] is True
    assert export_data["roundtrip_valid"] is True
    assert export_data["body_count"] == 2
    assert export_data["volume_drift_pct"] < 0.5
    assert Path(export_data["output_path"]) == out_step.resolve()
    assert out_step.is_file()
    assert out_step.read_bytes().startswith(b"ISO-10303-21")


@pytest.mark.asyncio
async def test_cli_mcp_stdio_initialize_and_tools_list(tmp_path: Path) -> None:
    model_path = tmp_path / "model.py"
    shutil.copyfile(FLANGE_GOLDEN, model_path)

    cmd = _cad_command(
        "mcp",
        "--workspace",
        str(tmp_path),
        "--model",
        "model.py",
        "--kernel",
        "occt",
    )
    # The stdio transport builds its own environment. Point the installed entry
    # point at this checkout when using a virtualenv shared with another worktree.
    server = StdioServerParameters(
        command=cmd[0], args=cmd[1:], env={"PYTHONPATH": str(REPO_ROOT)}
    )
    async with stdio_client(server) as streams, ClientSession(*streams) as client:
        init_result = await client.initialize()
        assert init_result.server_info.name == "cad"

        listing = await client.list_tools()
        assert len(listing.tools) == 12
        assert {
            "build_and_verify",
            "inspect_entities",
            "measure",
            "render_custom_view",
            "export_step",
            "get_human_selection",
        } <= {tool.name for tool in listing.tools}

        sel_resp = await client.call_tool("get_human_selection", {})
        assert not sel_resp.is_error
        assert json.loads(sel_resp.content[0].text) == {
            "has_selection": False,
            "selection": None,
        }


def test_server_human_in_the_loop_with_viewer_dist(tmp_path: Path) -> None:
    static_dir = _ensure_viewer_dist()
    model_path = tmp_path / "model.py"
    shutil.copyfile(FLANGE_GOLDEN, model_path)

    app = create_app(
        model_path=model_path,
        kernel="occt",
        static_dir=static_dir,
        enable_watcher=False,
    )
    toolset = CadToolset(
        workspace=tmp_path,
        default_model="model.py",
        default_kernel="occt",
    )

    with TestClient(app) as client:
        # 1. Built Vite viewer bundle served at /
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "text/html" in index_resp.headers["content-type"]
        assert '<div id="root"></div>' in index_resp.text

        # 2. Build state, binary GLB, and PickMap endpoints
        state_resp = client.get("/api/state")
        assert state_resp.status_code == 200
        report = BuildReport.model_validate(state_resp.json()["report"])
        assert report.ok is True

        glb_resp = client.get(f"/api/model.glb?hash={report.content_hash}")
        assert glb_resp.status_code == 200
        assert glb_resp.headers["content-type"].startswith("model/gltf-binary")
        assert glb_resp.content.startswith(b"glTF")

        pick_resp = client.get(f"/api/pick-map?hash={report.content_hash}")
        assert pick_resp.status_code == 200
        pick_map = PickMap.model_validate(pick_resp.json())
        assert pick_map.content_hash == report.content_hash
        assert len(pick_map.bodies) == 1

        # 3. Simulate browser face click via POST /api/selection
        body = pick_map.bodies[0]
        clicked_face = next(
            (
                face
                for face in body.faces
                if face.provenance and re.search(r"model\.py:\d+", face.provenance)
            ),
            None,
        )
        assert clicked_face is not None, "Expected at least one face with model.py:line provenance"

        selection = SelectionContext(
            body=body.name,
            kind="face",
            entity_id=clicked_face.id,
            face_signature=clicked_face.signature,
            geom_type=clicked_face.geom_type,
            radius=clicked_face.radius,
            area_or_length=clicked_face.area_or_length,
            centroid=clicked_face.centroid,
            normal_or_axis=clicked_face.normal_or_axis,
            hit_point=clicked_face.centroid,
            provenance=clicked_face.provenance,
            timestamp="2026-12-29T00:00:00Z",
        )
        post_resp = client.post("/api/selection", json=selection.model_dump())
        assert post_resp.status_code == 200
        assert post_resp.json()["ok"] is True

        # 4. Agent CadToolset reads the exact same SelectionContext with model.py:line provenance
        agent_selection = toolset.get_human_selection()
        assert agent_selection["has_selection"] is True
        restored = SelectionContext.model_validate(agent_selection["selection"])
        assert restored == selection
        assert restored.provenance is not None
        assert re.search(r"model\.py:\d+", restored.provenance)


def test_cli_eval_kernel_and_agent_oracle(tmp_path: Path) -> None:
    # 1. Kernel comparison eval mode
    kernel_out = tmp_path / "kernel_scorecard.json"
    kernel_proc = _run_cad(
        "eval",
        "--mode",
        "kernel",
        "--kernels",
        "occt,manifold",
        "--cases",
        "t1_l_bracket,t1_pipe_flange",
        "--output",
        str(kernel_out),
    )
    assert kernel_proc.returncode == 0, kernel_proc.stderr
    assert "# Kernel Comparison Scorecard" in kernel_proc.stdout
    assert "t1_l_bracket" in kernel_proc.stdout
    assert "t1_pipe_flange" in kernel_proc.stdout
    assert kernel_out.is_file()

    kernel_card = KernelComparisonScorecard.model_validate_json(
        kernel_out.read_text(encoding="utf-8")
    )
    assert kernel_card.mode == "kernel"
    assert kernel_card.kernels == ["occt", "manifold"]
    assert set(kernel_card.per_case.keys()) == {"t1_l_bracket", "t1_pipe_flange"}
    summaries = {s.kernel: s for s in kernel_card.summaries}
    assert summaries["occt"].available is True
    assert summaries["occt"].checks_pass_count == 2
    assert summaries["manifold"].available is True
    assert summaries["manifold"].build_pass_count >= 1

    # 2. Agent oracle eval mode
    agent_out = tmp_path / "agent_scorecard.json"
    agent_proc = _run_cad(
        "eval",
        "--mode",
        "agent",
        "--oracle",
        "--cases",
        "t1_l_bracket",
        "--output",
        str(agent_out),
    )
    assert agent_proc.returncode == 0, agent_proc.stderr
    assert "# Agent Eval Scorecard" in agent_proc.stdout
    assert "t1_l_bracket" in agent_proc.stdout
    assert agent_out.is_file()

    agent_card = AgentScorecard.model_validate_json(
        agent_out.read_text(encoding="utf-8")
    )
    assert agent_card.mode == "agent"
    assert agent_card.model_name == "golden_oracle"
    assert agent_card.total_cases == 1
    assert agent_card.passed_cases == 1
    assert agent_card.pass_rate == pytest.approx(1.0)

    # 3. Baseline regression diff output works cleanly
    diff_proc = _run_cad(
        "eval",
        "--mode",
        "agent",
        "--oracle",
        "--cases",
        "t1_l_bracket",
        "--baseline",
        str(agent_out),
    )
    assert diff_proc.returncode == 0, diff_proc.stderr
    assert "## Regression Diff vs Baseline" in diff_proc.stdout
    assert "Delta:** +0.0%" in diff_proc.stdout


def test_cli_agent_subcommand_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_path = tmp_path / "model.py"
    scripted_source = """\
```python
from cad.dsl import Param, Params, Part


class PARAMS(Params):
    side = Param(10.0, min=5.0, max=20.0)


def build(p: PARAMS) -> Part:
    return Part.box(p.side, p.side, p.side)
```
"""

    def _fake_client(*_args: Any, **_kwargs: Any) -> ScriptedLLMClient:
        return ScriptedLLMClient(revisions=[scripted_source])

    monkeypatch.setattr("cad.agent.llm.OpenAICompatibleClient", _fake_client)

    code = cli_main(
        [
            "agent",
            str(model_path),
            "--prompt",
            "Create a 10 mm parametric cube.",
            "--kernel",
            "occt",
            "--max-iterations",
            "2",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["iterations"] == 1
    assert payload["final_report"]["bodies"][0]["volume"] == pytest.approx(
        1000.0, rel=1e-4
    )
    assert model_path.is_file()


def _make_zero_agent_baseline() -> AgentScorecard:
    return AgentScorecard(
        mode="agent",
        kernel="occt",
        model_name="baseline_zero",
        timestamp="2026-12-29T00:00:00+00:00",
        total_cases=1,
        passed_cases=0,
        pass_rate=0.0,
        pass_at_1=0.0,
        sweep_pass_rate=0.0,
        mean_visual_score=0.0,
        median_iterations=1.0,
        total_tokens=0,
        p50_ms=0.0,
        p95_ms=0.0,
        results=[
            CaseEvalResult(
                case_id="t1_l_bracket",
                tier=1,
                kernel="occt",
                passed=False,
                build_ok=False,
                gates_passed=0,
                gates_total=1,
                error="baseline failure",
            )
        ],
    )


def _make_zero_kernel_baseline() -> KernelComparisonScorecard:
    return KernelComparisonScorecard(
        mode="kernel",
        timestamp="2026-12-29T00:00:00+00:00",
        kernels=["occt"],
        summaries=[
            KernelBackendSummary(
                kernel="occt",
                version="baseline",
                available=True,
                total_cases=1,
                build_pass_count=0,
                checks_pass_count=0,
                valid_manifold_rate=0.0,
                step_roundtrip_pass_rate=0.0,
                mean_volume_drift_pct=None,
                p50_ms=0.0,
                p95_ms=0.0,
            )
        ],
        per_case={
            "t1_l_bracket": {
                "occt": CaseEvalResult(
                    case_id="t1_l_bracket",
                    tier=1,
                    kernel="occt",
                    passed=False,
                    build_ok=False,
                    gates_passed=0,
                    gates_total=1,
                    error="baseline failure",
                )
            }
        },
    )


def _make_collision_target(
    source: Path, target_dir: Path, name: str, collision_kind: str
) -> Path:
    if collision_kind == "direct":
        return source
    dest = target_dir / name
    if collision_kind == "symlink":
        dest.symlink_to(source)
        return dest
    if collision_kind == "hardlink":
        os.link(source, dest)
        return dest
    raise AssertionError(f"Unknown collision kind: {collision_kind}")


@pytest.mark.parametrize("subcommand", ["render", "export-step"])
@pytest.mark.parametrize("collision_kind", ["direct", "symlink", "hardlink"])
def test_cli_render_and_export_step_reject_source_collisions(
    tmp_path: Path, subcommand: str, collision_kind: str
) -> None:
    model_path = tmp_path / "model.py"
    shutil.copyfile(FLANGE_GOLDEN, model_path)
    original_bytes = model_path.read_bytes()

    ext = ".png" if subcommand == "render" else ".step"
    output_path = _make_collision_target(
        model_path, tmp_path, f"out_{collision_kind}{ext}", collision_kind
    )

    proc = _run_cad(
        subcommand,
        str(model_path),
        "--output",
        str(output_path),
        "--kernel",
        "occt",
    )
    assert proc.returncode == 1
    assert "collides" in proc.stderr.lower()
    assert str(output_path) in proc.stderr
    assert str(model_path) in proc.stderr
    assert model_path.read_bytes() == original_bytes


def test_cli_render_and_export_step_allow_distinct_outside_and_existing_outputs(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    model_path = model_dir / "model.py"
    shutil.copyfile(FLANGE_GOLDEN, model_path)
    original_bytes = model_path.read_bytes()

    outside_dir = tmp_path / "outside_outputs"
    outside_dir.mkdir()

    # Existing unrelated regular file outside model directory for render
    render_out = outside_dir / "existing_view.png"
    render_out.write_bytes(b"placeholder")
    render_proc = _run_cad(
        "render",
        str(model_path),
        "--output",
        str(render_out),
        "--kernel",
        "occt",
    )
    assert render_proc.returncode == 0, render_proc.stderr
    assert Path(render_proc.stdout.strip()) == render_out.resolve()
    with Image.open(render_out) as img:
        assert img.format == "PNG"
        assert img.width > 0 and img.height > 0
        img.verify()

    # New absolute file outside model directory for export-step
    step_out = outside_dir / "nested" / "flange.step"
    step_proc = _run_cad(
        "export-step",
        str(model_path),
        "--output",
        str(step_out),
        "--kernel",
        "occt",
    )
    assert step_proc.returncode == 0, step_proc.stderr
    export_data = json.loads(step_proc.stdout)
    assert export_data["ok"] is True
    assert Path(export_data["output_path"]) == step_out.resolve()
    assert step_out.read_bytes().startswith(b"ISO-10303-21")
    assert model_path.read_bytes() == original_bytes


@pytest.mark.parametrize("mode", ["agent", "kernel"])
@pytest.mark.parametrize("collision_kind", ["direct", "symlink", "hardlink"])
def test_cli_eval_rejects_baseline_output_collisions(
    tmp_path: Path, mode: str, collision_kind: str
) -> None:
    baseline_path = tmp_path / f"{mode}_baseline.json"
    baseline_card = (
        _make_zero_agent_baseline()
        if mode == "agent"
        else _make_zero_kernel_baseline()
    )
    baseline_path.write_text(
        baseline_card.model_dump_json(indent=2), encoding="utf-8"
    )
    original_bytes = baseline_path.read_bytes()

    output_path = _make_collision_target(
        baseline_path, tmp_path, f"{mode}_{collision_kind}.json", collision_kind
    )

    if mode == "agent":
        proc = _run_cad(
            "eval",
            "--mode",
            "agent",
            "--oracle",
            "--cases",
            "t1_l_bracket",
            "--baseline",
            str(baseline_path),
            "--output",
            str(output_path),
        )
    else:
        proc = _run_cad(
            "eval",
            "--mode",
            "kernel",
            "--kernels",
            "occt",
            "--cases",
            "t1_l_bracket",
            "--baseline",
            str(baseline_path),
            "--output",
            str(output_path),
        )

    assert proc.returncode == 1
    assert "collides" in proc.stderr.lower()
    assert str(output_path) in proc.stderr
    assert str(baseline_path) in proc.stderr
    assert baseline_path.read_bytes() == original_bytes


def test_cli_eval_baseline_diff_with_separate_output(tmp_path: Path) -> None:
    # 1. Agent mode: 0% baseline vs 100% current written to a separate output file
    agent_baseline = tmp_path / "agent_baseline.json"
    agent_baseline.write_text(
        _make_zero_agent_baseline().model_dump_json(indent=2), encoding="utf-8"
    )
    agent_baseline_bytes = agent_baseline.read_bytes()
    agent_output = tmp_path / "agent_current.json"

    agent_proc = _run_cad(
        "eval",
        "--mode",
        "agent",
        "--oracle",
        "--cases",
        "t1_l_bracket",
        "--baseline",
        str(agent_baseline),
        "--output",
        str(agent_output),
    )
    assert agent_proc.returncode == 0, agent_proc.stderr
    assert agent_baseline.read_bytes() == agent_baseline_bytes
    assert agent_output.is_file()
    agent_card = AgentScorecard.model_validate_json(
        agent_output.read_text(encoding="utf-8")
    )
    assert agent_card.pass_rate == pytest.approx(1.0)
    assert "## Regression Diff vs Baseline" in agent_proc.stdout
    assert "Baseline Pass Rate:** 0.0%" in agent_proc.stdout
    assert "Current Pass Rate:** 100.0%" in agent_proc.stdout
    assert "Delta:** +100.0%" in agent_proc.stdout

    # 2. Kernel mode: 0/1 baseline vs 1/1 current written to an existing unrelated file
    kernel_baseline = tmp_path / "kernel_baseline.json"
    kernel_baseline.write_text(
        _make_zero_kernel_baseline().model_dump_json(indent=2), encoding="utf-8"
    )
    kernel_baseline_bytes = kernel_baseline.read_bytes()
    kernel_output = tmp_path / "kernel_current.json"
    kernel_output.write_text("{}", encoding="utf-8")

    kernel_proc = _run_cad(
        "eval",
        "--mode",
        "kernel",
        "--kernels",
        "occt",
        "--cases",
        "t1_l_bracket",
        "--baseline",
        str(kernel_baseline),
        "--output",
        str(kernel_output),
    )
    assert kernel_proc.returncode == 0, kernel_proc.stderr
    assert kernel_baseline.read_bytes() == kernel_baseline_bytes
    kernel_card = KernelComparisonScorecard.model_validate_json(
        kernel_output.read_text(encoding="utf-8")
    )
    assert kernel_card.summaries[0].checks_pass_count == 1
    assert "## Kernel Regression Diff vs Baseline" in kernel_proc.stdout
    assert "| `occt` | 0/1 | 1/1 | +1 |" in kernel_proc.stdout


def test_cli_query_overrides(tmp_path: Path) -> None:
    from cad.kernel.occt import OcctKernel

    model = tmp_path / "model.py"
    model.write_text("""
from cad.dsl import Param, Params, Part

class PARAMS(Params):
    width = Param(10)
    height = Param(2)

def build(p):
    return Part.box(p.width, 10, p.height).named("plate")
""")
    args = (str(model), "--param", "width=25", "--param", "height=4", "--timeout", "60")
    measure = _run_cad("measure", *args, "--body-a", "plate")
    assert measure.returncode == 0, measure.stderr
    assert json.loads(measure.stdout)["mass_properties"]["volume"] == pytest.approx(1000)

    inspect = _run_cad("inspect", *args, "--body", "plate", "--min-area", "200")
    assert inspect.returncode == 0, inspect.stderr
    faces = json.loads(inspect.stdout)["entities"]
    assert [face["area_or_length"] for face in faces] == pytest.approx([250, 250])

    default = tmp_path / "default.png"
    wide = tmp_path / "wide.png"
    for output, options in [(default, (str(model),)), (wide, args)]:
        render = _run_cad("render", *options, "--preset", "top", "--output", str(output))
        assert render.returncode == 0, render.stderr
    with Image.open(default) as original, Image.open(wide) as overridden:
        assert original.tobytes() != overridden.tobytes()

    step = tmp_path / "wide.step"
    export = _run_cad("export-step", *args, "--output", str(step))
    assert export.returncode == 0, export.stderr
    kernel = OcctKernel()
    try:
        (plate,) = kernel.import_step(str(step)).values()
        assert kernel.mass_properties(plate).volume == pytest.approx(1000)
    finally:
        kernel.close()


def test_cli_timeout_and_passing_measurements(tmp_path: Path) -> None:
    model = tmp_path / "model.py"
    model.write_text("""
import time
from cad.dsl import Part, expect_custom

time.sleep(0.2)
RESULT = Part.box(1, 1, 1)
expect_custom("index_gap", True, "pad separation mm", actual=0.45)
""")
    args = ("build", str(model), "--no-render", "--timeout")
    failed = _run_cad(*args, "0.1")
    assert failed.returncode == 1
    assert "TIMEOUT" in failed.stdout
    passed = _run_cad(*args, "60")
    assert passed.returncode == 0, passed.stdout
    assert "PASS index_gap: actual=0.45 (pad separation mm)" in passed.stdout
    invalid = _run_cad(*args, "0")
    assert invalid.returncode == 1
    assert "timeout must be positive" in invalid.stderr


def test_cli_sweep_checks_non_default_clearance(tmp_path: Path) -> None:
    model = tmp_path / "model.py"
    model.write_text("""
from cad.dsl import Assembly, Param, Params, Part, expect_min_clearance

class PARAMS(Params):
    pose = Param("neutral", choices=["neutral", "fist", "pinch"])

def build(p):
    box = Part.box(1, 1, 1)
    offset = {"neutral": 2, "fist": 1.5, "pinch": 1}[p.pose]
    asm = Assembly().add("a", box).add_instance("b", box, (offset, 0, 0))
    expect_min_clearance(asm, 0.1)
    return asm
""")
    proc = _run_cad("build", str(model), "--no-render", "--sweep", "--json")
    assert proc.returncode == 1
    report = BuildReport.model_validate_json(proc.stdout)
    assert report.sweep is not None
    fist, pinch = report.sweep.samples
    assert fist.label == "pose_fist" and fist.ok
    assert pinch.label == "pose_pinch" and not pinch.ok
    assert "TOUCHING" in (pinch.error or "")


def test_export_gltf_protects_source_and_buffer(tmp_path: Path) -> None:
    source = tmp_path / "model.py"
    original = "from cad.dsl import Part\nRESULT=Part.box(1,2,3)"
    source.write_text(original)
    (tmp_path / "alias.bin").symlink_to("model.py")
    for args in (
        ("--output", "alias.gltf"),
        ("--format", "gltf", "--output", "same.bin"),
    ):
        proc = _run_cad("export", "model.py", *args, cwd=tmp_path)
        assert proc.returncode != 0 and "collides" in proc.stderr
        assert source.read_text() == original
        assert not (tmp_path / args[-1]).exists()


@pytest.mark.parametrize(
    "out,flag,value",
    [
        ("mf.step", "--schema", "AP203"),
        ("invalid.stl", "--linear-deflection", "-1"),
    ],
)
def test_manifold_export_rejects_unsupported_options(
    tmp_path: Path, out, flag, value
) -> None:
    (tmp_path / "model.py").write_text(
        "from cad.dsl import Part\nRESULT=Part.box(1,2,3)"
    )
    proc = _run_cad(
        "export",
        "model.py",
        "--kernel",
        "manifold",
        "--output",
        out,
        flag,
        value,
        cwd=tmp_path,
    )
    assert proc.returncode != 0
    assert not (tmp_path / out).exists()
