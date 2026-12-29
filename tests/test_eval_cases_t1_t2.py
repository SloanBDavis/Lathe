"""Run the real single-part corpus through the same entry points as candidate models."""

import ast
import runpy
import sys
from pathlib import Path

import pytest
import yaml

from cad.runtime import BuildOptions, build_model

ROOT = Path(__file__).resolve().parents[1] / "evals" / "cases"
CASES = (
    "t1_l_bracket",
    "t1_clevis",
    "t1_pipe_flange",
    "t1_stepped_pulley",
    "t1_motor_mount",
    "t1_shaft_collar",
    "t2_enclosure_lid",
    "t2_duct_transition",
    "t2_tube_manifold",
    "t2_spur_gear",
    "t2_cast_housing",
)
GATES = {
    "valid_manifold",
    "bbox_tolerance",
    "volume_tolerance",
    "topological_features",
    "held_out_sweep",
    "step_roundtrip",
}


@pytest.mark.parametrize("name", CASES)
def test_case_contract(name):
    case = ROOT / name
    for filename in (
        "case.yaml",
        "prompt.md",
        "golden_model.py",
        "checks.py",
        "rubric.yaml",
    ):
        assert (case / filename).is_file(), filename
    tree = ast.parse((case / "golden_model.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not node.level
            modules = [node.module]
        elif isinstance(node, ast.Import):
            modules = [item.name for item in node.names]
        else:
            continue
        for module in modules:
            assert (
                module == "cad.dsl" or module.split(".")[0] in sys.stdlib_module_names
            )

    metadata = yaml.safe_load((case / "case.yaml").read_text())
    assert metadata["id"] == name
    assert type(metadata["tier"]) is int and metadata["tier"] == int(name[1])
    assert isinstance(metadata["title"], str) and metadata["title"].strip()
    tags = metadata["tags"]
    assert (
        isinstance(tags, list)
        and tags
        and all(isinstance(t, str) and t.strip() for t in tags)
    )
    samples = metadata["held_out_sweeps"]
    assert isinstance(samples, list) and 1 <= len(samples) <= 2
    for sample in samples:
        assert isinstance(sample["label"], str) and sample["label"].strip()
        assert isinstance(sample["params"], dict) and sample["params"]
        assert all(
            isinstance(k, str) and type(v) in (int, float)
            for k, v in sample["params"].items()
        )

    checks = yaml.safe_load((case / "rubric.yaml").read_text())["checks"]
    assert isinstance(checks, list) and 3 <= len(checks) <= 5
    assert len({c["id"] for c in checks}) == len(checks)
    for check in checks:
        assert isinstance(check["id"], str) and check["id"].strip()
        assert isinstance(check["question"], str) and check["question"].endswith("?")
        assert check["required"] is True


@pytest.mark.parametrize("name", CASES)
def test_golden_model(name):
    case = ROOT / name
    model = case / "golden_model.py"
    report = build_model(model, BuildOptions(kernel="occt"))
    assert report.ok, report.errors
    prompt = (case / "prompt.md").read_text()
    assert "PARAMS" in prompt
    for key, field in report.params_schema["properties"].items():
        assert key in prompt
        assert field["minimum"] <= field["default"] <= field["maximum"]
        assert field["x-unit"]
    for sample in yaml.safe_load((case / "case.yaml").read_text())["held_out_sweeps"]:
        assert sample["params"].keys() <= report.params_values.keys()
        assert any(report.params_values[k] != v for k, v in sample["params"].items())

    run_checks = runpy.run_path(str(case / "checks.py"))["run_checks"]
    result = run_checks(model, report)
    assert {g["name"] for g in result["gates"]} == GATES
    for gate in result["gates"]:
        assert gate["passed"] is True, gate
        assert isinstance(gate["detail"], str)
        assert {"actual", "expected"} <= gate.keys()
    assert result["passed"] is True
    assert result["metrics"]["body_count"] == 1
    assert result["metrics"]["volume"] > 0
    assert result["metrics"]["volume_drift_pct"] < 0.5
