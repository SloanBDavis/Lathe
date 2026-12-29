import ast
import runpy
from pathlib import Path
from shutil import copyfile

import pytest
import yaml

from cad.runtime import BuildOptions, build_model
from cad.runtime.models import PickMap, SelectionContext

ROOT = Path(__file__).resolve().parents[1] / "evals" / "cases"
CASES = [
    "t3_spur_gearbox",
    "t3_robot_arm",
    "t3_pillow_block",
    "t3_bench_vise",
    "t4_gearbox_revision",
    "t4_robot_arm_revision",
    "t4_flange_face_pick",
    "t4_step_shaft_keyway",
    "t4_radial_engine_step",
]


@pytest.mark.parametrize("name", CASES)
def test_contract(name):
    case = ROOT / name
    spec = yaml.safe_load((case / "case.yaml").read_text())
    assert spec["id"] == name and spec["tier"] == int(name[1])
    assert spec["title"] and spec["tags"] and spec["held_out_sweeps"]
    required = ["golden_model.py", "prompt.md", "rubric.yaml", "checks.py"]
    if spec["tier"] == 4:
        assert (
            spec["max_diff_lines"] == 60 and spec["starter_model"] == "starter_model.py"
        )
        required.append(spec["starter_model"])
    if "step" in name:
        assert spec["fixture_module"] == "fixture.py"
        required.append(spec["fixture_module"])
    if "flange" in name:
        assert spec["selection_file"] == "selection.json"
        required.append(spec["selection_file"])
    for file in required:
        assert (case / file).read_text().strip()
    rubric = yaml.safe_load((case / "rubric.yaml").read_text())["checks"]
    assert 3 <= len(rubric) <= 5
    assert all(q["id"] and q["question"] and q["required"] is True for q in rubric)
    for script in case.glob("*_model.py"):
        for node in ast.walk(ast.parse(script.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.module in {"cad.dsl", "math"}
            if isinstance(node, ast.Import):
                assert all(alias.name == "math" for alias in node.names)


@pytest.mark.parametrize("name", CASES)
def test_golden(name, tmp_path):
    case = ROOT / name
    model = tmp_path / "golden_model.py"
    copyfile(case / model.name, model)
    if (case / "fixture.py").exists():
        ensure = runpy.run_path(str(case / "fixture.py"))["ensure_fixture_step"]
        ensure(tmp_path / "fixture.step")
    report = build_model(model, BuildOptions(kernel="occt"))
    assert report.ok, report.errors
    checks = runpy.run_path(str(case / "checks.py"))
    result = checks["run_checks"](model, report)
    assert result["passed"] is True, [g for g in result["gates"] if not g["passed"]]
    names = {g["name"] for g in result["gates"]}
    assert {
        "valid_manifold",
        "bbox_tolerance",
        "volume_tolerance",
        "topological_features",
        "held_out_sweep",
        "step_roundtrip",
    } <= names
    if name.startswith("t3"):
        assert "zero_interference" in names
    else:
        assert "revision_locality" in names


def test_selected_face(tmp_path):
    case = ROOT / "t4_flange_face_pick"
    selection = SelectionContext.model_validate_json(
        (case / "selection.json").read_text()
    )
    report = build_model(
        case / "starter_model.py",
        BuildOptions(kernel="occt", render_views=False, cache_root=tmp_path),
    )
    pick = PickMap.model_validate_json(Path(report.artifacts["pick_map"]).read_text())
    assert pick.bodies[0].name == selection.body
    face = next(
        f for f in pick.bodies[0].faces if f.signature == selection.face_signature
    )
    assert face.id == selection.entity_id and face.provenance == selection.provenance
    assert face.centroid == pytest.approx(selection.centroid)
