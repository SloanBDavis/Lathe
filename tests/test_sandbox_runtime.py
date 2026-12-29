import os
import time
from textwrap import dedent

import pytest
from PIL import Image

from cad.runtime import BuildOptions, build_model
from cad.runtime.models import (
    BuildReport,
    BuildStageError,
    CameraSpec,
    InterferenceReport,
    PickMap,
)
from cad.runtime.sandbox import (
    export_model_step,
    inspect_model_entities,
    measure_model,
    render_model_custom_view,
)

PARAMETRIC = """\
from cad.dsl import Param, Params, Part, expect_volume
class PARAMS(Params):
    width = Param(10, min=5, max=15)
def build(p):
    part = Part.box(p.width, 4, 3).named("plate")
    expect_volume(part, p.width * 12)
    return part
"""

ASSEMBLY = """\
from cad.dsl import Part, Assembly, expect_clearance, expect_no_interference
block = Part.box(10, 10, 10)
RESULT = Assembly().add("base", block).add_instance("slide", block, translate=(8,0,0))
expect_no_interference(RESULT)
expect_clearance("base", "slide", 1)
"""


def model(tmp_path, source=PARAMETRIC):
    path = tmp_path / "model.py"
    path.write_text(dedent(source))
    return path


def test_build_and_cache(tmp_path):
    path = model(
        tmp_path,
        PARAMETRIC
        + """
import os
from pathlib import Path
with Path("executions").open("a") as log:
    print(os.getpid(), file=log)
""",
    )
    opts = BuildOptions(params_override={"width": 12})
    report = build_model(path, opts)
    assert report.ok and report.stage_reached == 3, report.errors
    assert report.params_values == {"width": 12}
    assert report.bodies[0].volume == pytest.approx(144)
    assert report.assertions[0].passed
    root = tmp_path / ".cad-cache" / report.content_hash
    assert (root / "model.glb").read_bytes()[:4] == b"glTF"
    picks = PickMap.model_validate_json((root / "pick_map.json").read_bytes())
    assert all(f.provenance == "model.py:5" for f in picks.bodies[0].faces)
    with Image.open(root / "views/contact_sheet.png") as image:
        image.verify()
    assert (
        BuildReport.model_validate_json((root / "build_report.json").read_bytes())
        == report
    )
    assert build_model(path, opts) == report
    assert int((tmp_path / "executions").read_text()) != os.getpid()
    (root / "pick_map.json").unlink()
    opts.render_views = False
    assert build_model(path, opts).ok
    assert (root / "pick_map.json").is_file()
    assert len((tmp_path / "executions").read_text().splitlines()) == 2


@pytest.mark.parametrize(
    ("source", "code"),
    [
        ("def build(:", "SyntaxError"),
        ("raise ValueError('bad input')", "ValueError"),
        (
            'raise KernelError("FILLET_FAILED", "fillet", "bad edge", [42])',
            "FILLET_FAILED",
        ),
    ],
)
def test_stage_zero(tmp_path, source, code):
    path = model(tmp_path, "from cad.dsl import KernelError\n" + source)
    report = build_model(path)
    assert not report.ok and report.stage_reached == 0
    error = report.errors[0]
    assert isinstance(error, BuildStageError) and error.stage == 0
    assert error.code == code and error.line == 2
    assert str(path) in error.traceback
    if code == "FILLET_FAILED":
        assert error.op == "fillet" and "42" in error.message


def test_timeout(tmp_path):
    path = model(
        tmp_path,
        """
        import subprocess, sys
        subprocess.Popen([sys.executable, "-c",
            "import time, pathlib; pathlib.Path('started').touch(); "
            "time.sleep(2); pathlib.Path('leaked').touch()"])
        while True:
            pass
    """,
    )
    start = time.monotonic()
    report = build_model(path, BuildOptions(kernel="manifold", timeout_s=2.0))
    assert time.monotonic() - start < 6
    assert not report.ok and report.errors[0].stage == 0
    assert report.errors[0].code == "TIMEOUT"
    assert (tmp_path / "started").exists()
    time.sleep(1)
    assert not (tmp_path / "leaked").exists()


def test_interference_and_assertions(tmp_path):
    path = model(tmp_path, ASSEMBLY)
    report = build_model(path)
    assert not report.ok and report.stage_reached == 2
    (pair,) = report.interferences
    assert isinstance(pair, InterferenceReport)
    assert pair.overlap_volume == pytest.approx(200)
    assert pair.min_distance == 0
    assert [a.passed for a in report.assertions] == [False, False]
    assert all(e.stage == 2 for e in report.errors)
    measurement = measure_model(path, "base", "slide")
    assert measurement["mass_properties"]["volume"] == pytest.approx(1000)
    assert measurement["min_distance"]["distance"] == 0
    assert measurement["interference"]["overlap_volume"] == pytest.approx(200)


@pytest.mark.parametrize("brittle", [False, True])
def test_sweep(tmp_path, brittle):
    source = PARAMETRIC
    if brittle:
        source = source.replace(
            "part = Part", "if p.width == 15: return Part.box(0, 4, 3)\n    part = Part"
        )
    report = build_model(
        model(tmp_path, source), BuildOptions(run_sweep=True, render_views=brittle)
    )
    assert report.sweep and report.sweep.ran, report.errors
    assert report.ok == report.sweep.passed == (not brittle)
    low, high = report.sweep.samples
    assert low.valid and low.ok and low.total_volume == pytest.approx(60)
    assert high.params == {"width": 15}
    assert high.ok == (not brittle)
    if brittle:
        assert high.error and report.errors[0].stage == 2
        assert report.stage_reached == 2 and "contact_sheet" not in report.artifacts


def test_step_roundtrip(tmp_path):
    output = tmp_path / "plate.step"
    result = export_model_step(model(tmp_path), output, verify_roundtrip=True)
    assert output.stat().st_size > 0
    assert result["ok"] and result["roundtrip_valid"]
    assert result["body_count"] == result["imported_body_count"] == 1
    assert result["volume_drift_pct"] < 0.5


def test_swappable_kernels(tmp_path):
    path = model(tmp_path)
    keys = set()
    for kernel in ("occt", "manifold"):
        report = build_model(path, BuildOptions(kernel=kernel, render_views=False))
        assert report.ok and report.kernel == kernel, report.errors
        assert report.bodies[0].volume == pytest.approx(120)
        keys.add(report.content_hash)
    assert len(keys) == 2


def test_holes_inspection_and_view(tmp_path):
    path = model(
        tmp_path,
        """
        from cad.dsl import Part
        RESULT = Part.box(10,10,3).cut(Part.cylinder(2,3).translate(5,5,0)).named('plate')
    """,
    )
    report = build_model(path, BuildOptions(render_views=False))
    (hole,) = report.bodies[0].hole_summary
    assert hole["radius"] == 2
    faces = inspect_model_entities(path, "plate")
    (cylinder,) = [f for f in faces if f["geom_type"] == "cylinder"]
    assert cylinder["provenance"] and cylinder["radius"] == 2
    output = tmp_path / "view.png"
    assert (
        render_model_custom_view(
            path,
            output,
            CameraSpec(preset="top"),
            highlight_entities=[("plate", cylinder["id"])],
            bodies=["plate"],
        )
        == output
    )
    with Image.open(output) as image:
        image.verify()
