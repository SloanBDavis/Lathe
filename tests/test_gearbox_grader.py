from pathlib import Path

import pytest

from cad.runtime import BuildOptions, build_model
from evals.cases.t3_planetary_gearbox.checks import run_checks

EVALS = Path(__file__).resolve().parents[1] / "evals"
GOLDEN = EVALS / "cases/t3_planetary_gearbox"
RESULTS = EVALS / "results/planetary-h2h-2026-12-29"


def grade(path, tmp_path, starter=None):
    report = build_model(
        path,
        BuildOptions(
            cache_root=tmp_path / "cache",
            use_cache=False,
            render_views=False,
            timeout_s=120,
        ),
    )
    assert report.ok, report.errors
    result = run_checks(path, report, starter_model_path=starter)
    return result, {g["name"]: g["passed"] for g in result["gates"]}


@pytest.mark.parametrize("source", ["golden", "neon", "astra"])
@pytest.mark.parametrize("ratio", [4, 5])
def test_gearboxes(monkeypatch, tmp_path, source, ratio):
    monkeypatch.setenv("LATHE_EXPECTED_RATIO", str(ratio))
    starter = None
    if source == "golden":
        path = GOLDEN / ("golden_model.py" if ratio == 4 else "golden_model_5to1.py")
    else:
        path = RESULTS / source / f"model_{ratio}to1.py"
        if ratio == 5:
            starter = path.with_name("model_4to1.py")
    result, gates = grade(path, tmp_path, starter)
    assert result["passed"], [g for g in result["gates"] if not g["passed"]]
    assert len(gates) == (18 if starter else 17)
    assert not starter or gates["revision_locality"]
    assert gates["carrier"] and gates["running_clearance"]
    assert result["metrics"]["carrier_candidates"] == ["carrier"]
    assert result["metrics"]["min_running_clearance"] >= 0.3


@pytest.mark.parametrize("collision", [False, True], ids=["missing", "touching_cover"])
def test_defective_carrier(monkeypatch, tmp_path, collision):
    monkeypatch.setenv("LATHE_EXPECTED_RATIO", "4")
    path = tmp_path / "model.py"
    # The cover recess ends 3 mm below its top.
    replacement = (
        'a.add_instance("carrier", carrier.cut(*pin_holes), (0, 0, top_z - 3 - carrier_z1))'
        if collision
        else ""
    )
    path.write_text(
        (GOLDEN / "golden_model.py")
        .read_text()
        .replace('a.add("carrier", carrier.cut(*pin_holes))', replacement)
    )
    result, gates = grade(path, tmp_path)
    assert not result["passed"]
    assert gates["carrier"] == collision
    if collision:
        assert result["metrics"]["running_clearances"]["carrier|housing_cover"] == 0
        assert not gates["running_clearance"]
