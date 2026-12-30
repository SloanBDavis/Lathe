import json

import httpx
import pytest
from PIL import Image

from cad.runtime import BuildOptions, build_model
from cad.runtime.sandbox import export_model_step
from evals.cadgenbench import (
    discover_cadgenbench_cases,
    fetch_cadgenbench_fixtures,
    grade_against_reference_step,
)
from evals.schema import EvalCaseSpec


def box(path, width):
    path.write_text(f"""from cad.dsl import Params, Part
class PARAMS(Params):
    pass

def build(params: PARAMS) -> Part:
    return Part.box({width},20,30)
""")
    return path


def test_local_checkout(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("unexpected HTTP request")

    monkeypatch.setattr(httpx.Client, "send", offline)
    drawing = tmp_path / "drawing_to_3d" / "a"
    edit = tmp_path / "step_edit" / "b"
    drawing.mkdir(parents=True)
    edit.mkdir(parents=True)
    Image.new("RGB", (700, 450), "white").save(drawing / "drawing.png")
    export_model_step(box(tmp_path / "model.py", 10), drawing / "ground_truth.step")
    (edit / "input.step").write_bytes((drawing / "ground_truth.step").read_bytes())
    export_model_step(box(tmp_path / "model.py", 8), edit / "target.step")
    (edit / "prompt.json").write_text(json.dumps({"prompt": "Trim 2 mm"}))
    cases = discover_cadgenbench_cases(tmp_path)
    assert len(cases) == 2 and all(isinstance(c, EvalCaseSpec) for c in cases)
    assert cases[0].category == "drawing_to_3d" and cases[0].reference_images == [
        "drawing.png"
    ]
    assert (
        cases[1].category == "step_edit" and cases[1].input_step == edit / "input.step"
    )
    assert "Trim 2 mm" in cases[1].brief
    assert (
        discover_cadgenbench_cases(tmp_path, task_types=["step_edit"], limit=1)
        == cases[1:]
    )


def test_fetch_complete_case(tmp_path, monkeypatch):
    def request(self, url):
        paths = [
            {"rfilename": f"{case}/{file}"}
            for case in ("a", "b")
            for file in ("drawing.png", "gt.step")
        ]
        return httpx.Response(
            200,
            request=httpx.Request("GET", "https://huggingface.co" + url),
            json={"siblings": paths},
        )

    monkeypatch.setattr(httpx.Client, "get", request)
    assert fetch_cadgenbench_fixtures(tmp_path, limit=1) == tmp_path
    assert len(discover_cadgenbench_cases(tmp_path)) == 1


def test_reference_step_deltas(tmp_path):
    reference = tmp_path / "reference.step"
    model = tmp_path / "model.py"
    export_model_step(box(model, 10), reference)
    for width in (10, 10.1, 13):
        report = build_model(
            box(model, width), BuildOptions(render_views=False, use_cache=False)
        )
        grade = grade_against_reference_step(model, reference, report)
        assert grade["passed"] == (width < 11), grade
        metrics = grade["metrics"]
        assert metrics["volume_delta_pct"] == pytest.approx((width - 10) * 10, abs=1e-6)
        assert metrics["bbox_delta_mm"] == pytest.approx(width - 10, abs=1e-6)
        assert metrics["surface_hausdorff_mm"] == pytest.approx(width - 10, abs=1e-5)
        if width == 13:
            assert sum(not g["passed"] for g in grade["gates"]) >= 2


def test_published_layout_and_reference_oracle(tmp_path, monkeypatch):
    from evals.cadgenbench import load_cadgenbench_cases
    from evals.runner import run_agent_eval

    files = {
        "42/description.yaml": b"description: Edit the stock\ntask_type: editing\ninput_files: [input.step]\n",
        "42/edit_description.txt": b"Trim 2 mm",
        "42/input.step": b"stock",
    }

    def request(self, url):
        req = httpx.Request("GET", "https://huggingface.co" + url)
        if url == "/api/datasets/huggingface/cadgenbench":
            return httpx.Response(404, request=req)
        if url.startswith("/api/"):
            return httpx.Response(
                200,
                request=req,
                json={"siblings": [{"rfilename": name} for name in files]},
            )
        return httpx.Response(
            200, request=req, content=files[url.split("/resolve/main/")[1]]
        )

    monkeypatch.setattr(httpx.Client, "get", request)
    with pytest.raises(ValueError, match="ground_truth.step"):
        load_cadgenbench_cases(tmp_path, download=True)
    export_model_step(
        box(tmp_path / "box.py", 8), tmp_path / "42" / "ground_truth.step"
    )
    (case,) = load_cadgenbench_cases(tmp_path)
    assert "Trim 2 mm" in case.brief and "Edit the stock" in case.brief
    card = run_agent_eval(backend="oracle", cadgenbench_dir=tmp_path)
    assert card.passed_cases == 1, card.results


def test_split_cylinder_faces_pass_area_weighted_distribution(tmp_path):
    """[M2] 180-degree-split cylindrical STEP faces must not false-fail exact solids."""
    from contextlib import closing

    from cad.kernel.occt import OcctKernel

    split_ref_model = tmp_path / "split_ref.py"
    split_ref_model.write_text(
        """from cad.dsl import Params, Part, Plane, Sketch

class PARAMS(Params):
    pass

def build(params: PARAMS) -> Part:
    outer = (
        Sketch(Plane.xy(0))
        .move_to(20, 0)
        .arc_to((0, 20), (-20, 0))
        .arc_to((0, -20), (20, 0))
        .close()
        .extrude(30)
    )
    inner = (
        Sketch(Plane.xy(-1))
        .move_to(10, 0)
        .arc_to((0, 10), (-10, 0))
        .arc_to((0, -10), (10, 0))
        .close()
        .extrude(32)
    )
    return outer.cut(inner)
""",
        encoding="utf-8",
    )
    reference = tmp_path / "split_hollow_cyl.step"
    export_model_step(split_ref_model, reference)

    candidate = tmp_path / "candidate.py"
    candidate.write_text(
        """from cad.dsl import Params, Part

class PARAMS(Params):
    pass

def build(params: PARAMS) -> Part:
    return Part.cylinder(20, 30).cut(Part.cylinder(10, 32).translate(0, 0, -1))
""",
        encoding="utf-8",
    )
    cand_step = tmp_path / "cand.step"
    export_model_step(candidate, cand_step)

    # Confirm the reference genuinely has split 180-deg cylindrical faces (4 vs 2)
    with closing(OcctKernel()) as kernel:
        (ref_shape,) = kernel.import_step(str(reference)).values()
        (cand_shape,) = kernel.import_step(str(cand_step)).values()
        ref_cyls = sum(
            1 for f in kernel.entities(ref_shape, "face") if f.geom_type == "cylinder"
        )
        cand_cyls = sum(
            1 for f in kernel.entities(cand_shape, "face") if f.geom_type == "cylinder"
        )
    assert ref_cyls == 4 and cand_cyls == 2

    report = build_model(candidate, BuildOptions(render_views=False, use_cache=False))
    assert report.ok
    grade = grade_against_reference_step(candidate, reference, report)
    assert grade["passed"], grade
    assert grade["metrics"]["face_type_distribution"] < 1e-6
