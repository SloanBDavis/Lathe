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


@pytest.mark.parametrize("variant", ["washer", "bushed", 0, 0.29, 0.31])
def test_engagement_and_clamps(monkeypatch, tmp_path, variant):
    monkeypatch.setenv("LATHE_EXPECTED_RATIO", "4")
    path = tmp_path / "model.py"
    src = (GOLDEN / "golden_model.py").read_text()
    line = 'a.add("carrier", carrier.cut(*pin_holes))'
    renamed = line.replace('"carrier"', '"spider"')
    if variant == "washer":
        replacement = 'a.add("washer", tube(33,8,37,38))'
    elif variant == "bushed":
        src = src.replace(
            "Part.cylinder(r_pin, CARRIER_T + 2)", "Part.cylinder(6.5, CARRIER_T + 2)"
        )
        replacement = (
            renamed
            + """
    for j,(x,y) in enumerate(planets):
        a.add_instance(f"sleeve{j}",tube(6.5,3,30,36),(x,y,0))"""
        )
    else:
        # The original collar also touches all three planets at z=28.
        # Relieve the underside for the threshold tests, keeping the outer
        # seating land on the ring so only the carrier gap is limiting.
        collar = f"tube(46.375, {34 + variant}, 28, 32)"
        if variant:
            collar += ".cut(Part.cylinder(43, 2).translate(0, 0, 27))"
        replacement = f'a.add("collar", {collar})\n    ' + renamed
    path.write_text(src.replace(line, replacement))
    result, gates = grade(path, tmp_path)
    assert gates["carrier"] == (variant != "washer")
    if isinstance(variant, (int, float)):
        assert result["metrics"]["running_clearances"]["spider|collar"] == variant
        gaps = result["metrics"]["running_clearances"]
        assert all(
            gaps[f"planet_{i}|collar"] == (1 if variant else 0) for i in (1, 2, 3)
        )
        assert gates["running_clearance"] == (variant >= 0.3)
    assert result["passed"] == (variant in ("bushed", 0.31)), [
        g for g in result["gates"] if not g["passed"]
    ]


def test_heavy_straddle_and_incomplete_evidence(monkeypatch, tmp_path):
    from evals.cases.t3_planetary_gearbox import checks

    monkeypatch.setenv("LATHE_EXPECTED_RATIO", "4")
    path = tmp_path / "model.py"
    src = (RESULTS / "neon/model_4to1.py").read_text()
    path.write_text(
        src.replace("5.5, min=4.0, max=8.0", "22.0, min=4.0, max=24.0").replace(
            '"carrier"', '"yoke"'
        )
    )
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
    volumes = {b.name: b.volume for b in report.bodies}
    assert volumes["yoke"] > volumes["housing_cover"]
    result = run_checks(path, report)
    assert result["passed"], [g for g in result["gates"] if not g["passed"]]
    assert result["metrics"]["carrier_candidates"] == ["yoke"]
    load = checks._load_shapes
    for missing in (True, False):

        def incomplete(path, missing=missing):
            k, shapes = load(path)
            if missing:
                shapes.pop("housing_cover")
            else:

                def broken(*args):
                    raise RuntimeError("distance unavailable")

                monkeypatch.setattr(k, "min_distance", broken)
            return k, shapes

        monkeypatch.setattr(checks, "_load_shapes", incomplete)
        result = run_checks(path, report)
        assert not result["passed"] and result["gates"][-1]["name"] == "verification"
