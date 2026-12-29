import os
import time
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest
from PIL import Image

from cad.runtime import BuildOptions, build_model
from cad.runtime._worker import _export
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
    run_sweep,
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


def test_multibody_entity_ids_and_isolated_highlight(tmp_path):
    path = model(
        tmp_path,
        """
        from cad.dsl import Part, Assembly
        b1 = Part.box(10, 10, 10)
        b2 = Part.box(10, 10, 10).translate(20, 0, 0)
        RESULT = Assembly().add("b1", b1).add("b2", b2)
        """,
    )
    report = build_model(path, BuildOptions(kernel="occt", render_views=False))
    assert report.ok, report.errors
    picks = PickMap.model_validate_json(Path(report.artifacts["pick_map"]).read_bytes())
    pm_face_ids = [f.id for f in picks.bodies[1].faces]
    pm_edge_ids = [e.id for e in picks.bodies[1].edges]
    assert pm_face_ids == [
        f["id"] for f in inspect_model_entities(path, "b2", kind="face")
    ]
    assert pm_edge_ids == [
        e["id"] for e in inspect_model_entities(path, "b2", kind="edge")
    ]

    output = tmp_path / "highlight.png"
    render_model_custom_view(
        path,
        output,
        CameraSpec(preset="iso"),
        highlight_entities=[("b2", pm_edge_ids[0])],
        bodies=["b2"],
    )
    arr = np.array(Image.open(output))
    accent = int(
        np.sum((arr[:, :, 0] > 230) & (arr[:, :, 1] < 140) & (arr[:, :, 2] < 60))
    )
    assert accent > 0


def test_sweep_hanging_sample_stage2_timeout_and_cleanup(tmp_path):
    path = model(
        tmp_path,
        """
        import subprocess, sys
        from cad.dsl import Param, Params, Part
        class PARAMS(Params):
            width = Param(10, min=5, max=15)
        def build(p):
            if p.width == 15:
                subprocess.Popen([
                    sys.executable, "-c",
                    "import time, pathlib; time.sleep(2); pathlib.Path('leaked_sweep').touch()"
                ])
                while True:
                    pass
            return Part.box(p.width, 4, 3)
        """,
    )
    report = build_model(
        path,
        BuildOptions(
            kernel="manifold", run_sweep=True, render_views=True, timeout_s=2.0
        ),
    )
    assert not report.ok and report.stage_reached == 2
    assert report.sweep is not None and report.sweep.ran and not report.sweep.passed
    assert report.errors[0].stage == 2 and report.errors[0].code == "SWEEP_FAILED"
    assert "contact_sheet" not in report.artifacts
    low, high = report.sweep.samples
    assert low.ok and low.valid
    assert not high.ok and high.error and "TIMEOUT" in high.error
    time.sleep(2.2)
    assert not (tmp_path / "leaked_sweep").exists()


def test_sweep_passing_renders_contact_sheet(tmp_path):
    path = model(tmp_path, PARAMETRIC)
    report = build_model(
        path, BuildOptions(kernel="manifold", run_sweep=True, render_views=True)
    )
    assert report.ok and report.stage_reached == 3, report.errors
    assert report.sweep is not None and report.sweep.ran and report.sweep.passed
    assert "contact_sheet" in report.artifacts
    with Image.open(report.artifacts["contact_sheet"]) as image:
        image.verify()


def test_run_sweep_preserves_cached_contact_sheet(tmp_path):
    path = model(
        tmp_path,
        """
        from pathlib import Path
        from cad.dsl import Param, Params, Part
        with Path("runs.log").open("a") as f:
            f.write("run\\n")
        class PARAMS(Params):
            width = Param(10, min=5, max=15)
        def build(p):
            return Part.box(p.width, 4, 3)
        """,
    )
    r1 = build_model(path, BuildOptions(render_views=True))
    assert r1.ok and "contact_sheet" in r1.artifacts
    sweep = run_sweep(path)
    assert sweep.ran and sweep.passed
    runs_after_sweep = len((tmp_path / "runs.log").read_text().splitlines())
    r2 = build_model(path, BuildOptions(render_views=True))
    assert r2.ok and "contact_sheet" in r2.artifacts
    assert len((tmp_path / "runs.log").read_text().splitlines()) == runs_after_sweep


def test_sweep_preserves_complete_rendered_entry(tmp_path):
    height_file = tmp_path / "height.txt"
    height_file.write_text("3", encoding="utf-8")
    path = model(
        tmp_path,
        """
        from pathlib import Path
        from cad.dsl import Param, Params, Part
        with Path("runs.log").open("a", encoding="utf-8") as f:
            f.write("run\\n")
        class PARAMS(Params):
            width = Param(10, min=5, max=15)
        def build(p):
            height = float(Path("height.txt").read_text(encoding="utf-8"))
            return Part.box(p.width, 4, height).named("plate")
        """,
    )
    r1 = build_model(path, BuildOptions(render_views=True))
    assert r1.ok and r1.stage_reached == 3, r1.errors
    assert r1.bodies[0].volume == pytest.approx(120)

    entry = tmp_path / ".cad-cache" / r1.content_hash
    cached_files = {
        "glb": entry / "model.glb",
        "pick_map": entry / "pick_map.json",
        "build_report": entry / "build_report.json",
        "contact_sheet": entry / "views/contact_sheet.png",
    }
    snapshot = {
        name: file_path.read_bytes() for name, file_path in cached_files.items()
    }

    height_file.write_text("6", encoding="utf-8")

    sweep = run_sweep(path)
    assert sweep.ran and sweep.passed
    assert [s.total_volume for s in sweep.samples] == [
        pytest.approx(120),
        pytest.approx(360),
    ]
    assert {
        name: file_path.read_bytes() for name, file_path in cached_files.items()
    } == snapshot

    direct = build_model(path, BuildOptions(run_sweep=True, render_views=False))
    assert direct.ok and direct.bodies[0].volume == pytest.approx(240)
    assert direct.sweep is not None and direct.sweep.ran and direct.sweep.passed
    assert [s.total_volume for s in direct.sweep.samples] == [
        pytest.approx(120),
        pytest.approx(360),
    ]
    assert direct.artifacts == {}
    assert {
        name: file_path.read_bytes() for name, file_path in cached_files.items()
    } == snapshot

    runs_before_hit = len(
        (tmp_path / "runs.log").read_text(encoding="utf-8").splitlines()
    )
    r2 = build_model(path, BuildOptions(render_views=True))
    assert r2 == r1
    assert r2.bodies[0].volume == pytest.approx(120)
    assert (
        len((tmp_path / "runs.log").read_text(encoding="utf-8").splitlines())
        == runs_before_hit
    )
    assert {
        name: file_path.read_bytes() for name, file_path in cached_files.items()
    } == snapshot

    empty_cache = tmp_path / "empty-cache"
    published = build_model(
        path,
        BuildOptions(run_sweep=True, render_views=False, cache_root=empty_cache),
    )
    assert published.ok and published.bodies[0].volume == pytest.approx(240)
    assert (
        published.sweep is not None and published.sweep.ran and published.sweep.passed
    )
    assert [s.total_volume for s in published.sweep.samples] == [
        pytest.approx(120),
        pytest.approx(360),
    ]
    assert set(published.artifacts) == {"glb", "pick_map", "build_report"}
    assert all(Path(artifact).is_file() for artifact in published.artifacts.values())
    assert BuildReport.model_validate_json(
        Path(published.artifacts["build_report"]).read_bytes()
    ).bodies[0].volume == pytest.approx(240)


def test_stage1_empty_void_body_clean_error(tmp_path):
    path = model(
        tmp_path,
        """
        from OCP.TopoDS import TopoDS_Compound
        from OCP.BRep import BRep_Builder
        from cad.dsl import Assembly, Part
        from cad.dsl.context import current_context
        p = Part.box(10, 10, 10)
        comp = TopoDS_Compound()
        BRep_Builder().MakeCompound(comp)
        current_context().kernel._shapes[p.shape_id] = comp
        good = Part.box(5, 5, 5)
        RESULT = Assembly().add("empty", p).add("good", good)
        """,
    )
    report = build_model(path, BuildOptions(kernel="occt", render_views=False))
    assert not report.ok and report.stage_reached == 1
    assert [e.code for e in report.errors] == ["NON_MANIFOLD"]
    assert len(report.bodies) == 2
    assert report.bodies[0].name == "empty" and not report.bodies[0].valid
    assert report.bodies[0].volume == 0.0
    assert report.bodies[1].name == "good" and report.bodies[1].valid
    assert report.bodies[1].volume == pytest.approx(125.0)


def test_export_verify_zero_volume_guard(tmp_path):
    from types import SimpleNamespace

    class _ZeroKernel:
        def export_step(self, parts, output):
            Path(output).write_text("ISO-10303-21;")

        def import_step(self, output):
            return {"empty": 2}

        def mass_properties(self, shape_id):
            return SimpleNamespace(volume=0.0)

        def validate(self, shape_id):
            return SimpleNamespace(valid=True, is_closed_manifold=True)

    part = SimpleNamespace(shape_id=1, allow_multi_solid=False)
    result = _export(
        _ZeroKernel(), {"empty": part}, str(tmp_path / "empty.step"), verify=True
    )
    assert not result["ok"]
    assert not result["roundtrip_valid"]
    assert result["volume_drift_pct"] == 0.0


@pytest.mark.parametrize("backend", ["occt", "manifold"])
def test_stage1_disconnected_solids(tmp_path, backend):
    source = """\
from cad.dsl import Part
block = Part.box(2, 2, 2)
RESULT = (block | block.translate(5, 0, 0))
"""
    options = BuildOptions(kernel=backend, render_views=False)
    rejected = build_model(model(tmp_path, source), options)
    assert not rejected.ok and rejected.stage_reached == 1
    assert [e.code for e in rejected.errors] == ["NON_MANIFOLD"]
    assert rejected.bodies[0].solid_count == 2
    allowed = build_model(
        model(tmp_path, source + "RESULT = RESULT.as_multi_solid()"), options
    )
    assert allowed.ok and allowed.stage_reached == 2, allowed.errors
    assert allowed.bodies[0].solid_count == 2


def test_verify_reuses_interference(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from cad.dsl import Assembly, Part, build_context, expect_no_interference
    from cad.kernel import get_kernel
    from cad.runtime._worker import _verify
    from cad.runtime.sandbox import _report

    kernel = get_kernel()
    try:
        with build_context(kernel) as ctx:
            query = Mock(wraps=kernel.interference)
            monkeypatch.setattr(kernel, "interference", query)
            block = Part.box(10, 10, 10)
            asm = Assembly().add("a", block).add_instance("b", block, (5, 0, 0))
            expect_no_interference(asm)
            report = _report(tmp_path / "model.py", BuildOptions(), "test")
            _verify(ctx, ctx.named_parts, report)
            query.assert_called_once()
            assert report.interferences[0].overlap_volume == pytest.approx(500)
            assert not report.assertions[0].passed
    finally:
        kernel.close()


def test_export_rejects_unexpected_split(tmp_path):
    from unittest.mock import Mock

    from cad.dsl import Part, ValidationResult

    kernel = Mock()
    kernel.import_step.return_value = {"body": 2}
    kernel.mass_properties.return_value.volume = 10.0
    kernel.validate.return_value = ValidationResult(True, True, 2, ())
    for allow in (False, True):
        part = Part(1, allow_multi_solid=allow)
        result = _export(kernel, {"body": part}, str(tmp_path / "body.step"), True)
        assert result["ok"] is result["roundtrip_valid"] is allow
        kernel.validate.assert_called_with(2, allow_multi_solid=allow)


@pytest.mark.parametrize("highlights", [[], [("b", 1)]])
def test_render_primes_only_required_bodies(tmp_path, monkeypatch, highlights):
    from unittest.mock import Mock

    from cad.dsl import BuildContext, Part
    from cad.runtime import _worker, renderer

    parts = {"a": Part(1), "b": Part(2)}
    ctx = BuildContext(Mock())
    prime = Mock()
    monkeypatch.setattr(_worker, "_load", lambda *_: (parts, None))
    monkeypatch.setattr(_worker, "_prime_entities", prime)
    monkeypatch.setattr(renderer, "render_custom_view", Mock())
    args = {
        "bodies": ["b"],
        "highlights": highlights,
        "output": tmp_path / "view.png",
        "camera": {"preset": "iso"},
        "plane": None,
    }
    _worker._execute(
        ctx, {"action": "render", "args": args, "linear": 0.1, "angular": 0.1}, None
    )
    prime.assert_called_once_with(
        ctx.kernel, parts if highlights else {"b": parts["b"]}
    )
    ctx.kernel.tessellate.assert_called_once_with(2, 0.1, 0.1)
