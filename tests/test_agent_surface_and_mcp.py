import base64
import csv
import json
import math
import os
from contextlib import asynccontextmanager
from inspect import signature
from pathlib import Path
from xml.etree import ElementTree

import anyio
import pytest
from jsonschema import Draft202012Validator
from mcp import ClientSession
from mcp.shared.memory import create_client_server_memory_streams
from PIL import Image

from cad import dsl
from cad.agent.llm import ScriptedLLMClient, encode_image_content_part
from cad.agent.loop import (
    _DSL_CHEAT_SHEET,
    _SYSTEM_PROMPT,
    AgentLoop,
    AgentLoopConfig,
    _format_build_diagnostics,
    _summarize_report_for_critic,
)
from cad.agent.mcp_server import create_mcp_server
from cad.agent.tools import CadToolset
from cad.cli import main as cli_main
from cad.runtime.models import BuildReport, FallbackReport

_SIMPLE_BOX = "from cad.dsl import Part\nRESULT = Part.box(8, 6, 4)\n"
_FILLETED_BOX = """\
from cad.dsl import Part, Z

box = Part.box(10, 8, 6)
RESULT = box.fillet(box.edges().parallel_to(Z), 1)
"""
_GEOMETRY_MODEL = """\
from cad.dsl import Assembly, Part, Plane, feature, tag

with feature("stock"), tag("cast"):
    box = Part.box(8, 6, 4)
drilled = box.hole(2, plane=Plane.xy(4), center=(4, 3),
                   feature="bore", tags=("machined",)).tag("finished")
RESULT = (Assembly().add("box", box).add_instance("drilled", drilled, (0, 12, 0))
                    .add_instance("pin", Part.cylinder(2, 5), (15, 0, 0)))
"""
_MATERIAL_MODEL = """\
from cad.dsl import AL_6061, STEEL_304, Assembly, Param, Params, Part, Plane

class PARAMS(Params):
    plates = Param(2, min=1, max=2)

def build(p):
    plate = (Part.box(10, 8, 4).hole(2, plane=Plane.xy(4), center=(5, 4))
             .with_material(AL_6061))
    pin = Part.cylinder(2, 5).with_material(STEEL_304)
    assembly = (Assembly("hardware").add("plate", plate, color=(0.2, 0.4, 0.6),
                                         group="frame")
                                    .add_instance("pin", pin, (20, 0, 0),
                                                  color=(0.8, 0.2, 0.1),
                                                  group="motion/fasteners"))
    if p.plates == 2:
        assembly.add_instance("plate_copy", plate, (0, 12, 0))
    return assembly
"""
_POSE_MODEL = """\
from cad.dsl import Assembly, Part

base = Part.box(8, 2, 2, centered=(False, True, False))
link = Part.box(6, 2, 2, centered=(False, True, False))
RESULT = (Assembly().add("base", base).add("link", link)
          .add_revolute_joint("hinge", "base", "link", origin=(9, 0, 0))
          .define_pose("open", {"hinge": 0})
          .define_pose("colliding", {"hinge": 180}))
"""
_MULTI_AXIS_POSE_MODEL = """\
from cad.dsl import Assembly, Part

block = Part.box(2, 2, 2)
RESULT = (Assembly().add("base", block).add("slide", block).add("pivot", block)
          .add_cylindrical_joint("cyl", "base", "slide", origin=(10, 0, 0),
                                 limits=((-90, 90), (0, 10)))
          .add_ball_joint("ball", "base", "pivot", origin=(0, 10, 0),
                          limits=((-90, 90),) * 3)
          .define_pose("tilted", {"cyl": (30, 4), "ball": (15, -20, 25)}))
"""
_TRIMMED_CYLINDERS_MODEL = """\
from cad.dsl import Assembly, Part

stock = Part.box(8, 8, 4)
cutter = Part.cylinder(1, 6).translate(4, 4, -1)
left = Part.box(4, 8, 4).cut(cutter)
right = Part.box(4, 8, 4).translate(4, 0, 0).cut(cutter)
split_bore = left.union(right, simplify=False).rotate((1, 2, 0), 27)
notch = stock.cut(Part.cylinder(1, 6).translate(0, 4, -1))
boss = stock.union(Part.cylinder(1, 3).translate(4, 4, 3))
RESULT = (Assembly().add("split_bore", split_bore)
                    .add_instance("notch", notch, (20, 0, 0))
                    .add_instance("boss", boss, (40, 0, 0)))
"""


def test_cheat_sheet_covers_dsl_exports():
    members = {
        dsl.Part: """box cylinder cone sphere torus wedge extrude revolve sweep loft hole
            counterbore_hole countersink_hole metric_clearance_hole metric_tapped_hole thread rib
            pattern_grid pattern_linear pattern_circular fillet fillet_variable chamfer chamfer_angle
            shell offset_3d thicken draft union cut intersect split section imprint wrap_cylinder
            emboss_cylinder heal translate rotate mirror
            defeature principal_inertia classify_point classify_points contains_point closest_point
            eval_face eval_edge adjacent_faces edges_of_face faces_of_edge tangent_edges tag faces edges
            with_material mass_g project_hlr export_svg export_dxf export_step export_iges export_brep
            export_stl import_step import_iges import_brep import_stl with_mesh_quality""",
        dsl.Sketch: """rect rounded_rect regular_polygon polygon circle ellipse bezier spline slot
            move_to line_to arc_to close hole polygon_hole circle_hole slot_hole mirror offset from_dxf""",
        dsl.Wire3D: "move_to line_to arc_to circle ellipse spline bezier helix",
        dsl.Surface: "bspline interpolate bezier coons filling planar ruled extrude revolve sew sew_to_solid thicken",
        dsl.EdgeSelector: """tangent_chain from_feature tagged between_features
            parallel_to perpendicular_to circular linear radius near""",
        dsl.FaceSelector: """from_feature tagged top bottom left right front back largest
            smallest planar cylindrical normal_to""",
        dsl.Assembly: """add add_instance add_joint add_fixed_joint add_revolute_joint
            add_prismatic_joint add_cylindrical_joint add_ball_joint define_pose solve_pose verify_poses
            mass_properties bom project_hlr export_svg export_dxf export_step export_iges export_stl export_gltf""",
        dsl.Plane: "xy",
    }
    exports = [
        "Joint",
        "Param",
        "Params",
        "Plane",
        "Material",
        "AL_6061",
        "AL_7075",
        "STEEL_304",
        "STEEL_4140",
        "TI_6AL4V",
        "BRASS_C360",
        "TPU_95A",
        "PLA",
        "PETG",
        "ABS",
        "DELRIN_POM",
        "NYLON_PA12",
        "COPPER_C110",
        "CARBON_CF",
        "X",
        "Y",
        "Z",
        "NEG_X",
        "NEG_Y",
        "NEG_Z",
        "feature",
        "tag",
        "expect_volume",
        "expect_bbox",
        "expect_clearance",
        "expect_no_interference",
        "expect_custom",
        "expect_poses_valid",
        "expect_min_clearance",
    ]
    for name in [*exports, *(cls.__name__ for cls in members)]:
        assert name in dsl.__all__
        assert name in _DSL_CHEAT_SHEET
    for cls, names in members.items():
        for name in names.split():
            assert hasattr(cls, name), f"{cls.__name__}.{name}"
            assert name in _DSL_CHEAT_SHEET
    keywords = {
        dsl.Param: "default min max unit choices",
        dsl.Part.sweep: "mode binormal aux_spine scale_law transition",
        dsl.Part.loft: "guides continuity start_vertex end_vertex",
        dsl.Part.fillet: "fillet_shape allow_radius_fallback",
        dsl.Part.chamfer: "ref_face",
        dsl.Part.shell: "join tolerance",
        dsl.Part.extrude: "draft_angle_deg",
        dsl.Part.union: "fuzzy_tol glue simplify",
        dsl.Part.faces: "feature tag",
        dsl.Part.edges: "feature tag",
        dsl.Assembly.add: "group",
        dsl.Part.export_step: "schema",
    }
    for method, names in keywords.items():
        assert set(names.split()) <= signature(method).parameters.keys()
    assert (
        signature(dsl.Part.fillet).parameters["allow_radius_fallback"].default is False
    )
    assert "Part.thread" in _DSL_CHEAT_SHEET
    assert "max_feasible_radius" in _DSL_CHEAT_SHEET
    assert _DSL_CHEAT_SHEET in _SYSTEM_PROMPT
    assert "reference images" in _SYSTEM_PROMPT


@asynccontextmanager
async def _mcp_session(workspace):
    server = create_mcp_server(workspace)
    async with (
        create_client_server_memory_streams() as (
            client_streams,
            server_streams,
        ),
        anyio.create_task_group() as tasks,
    ):
        tasks.start_soon(
            server.run, *server_streams, server.create_initialization_options()
        )
        async with ClientSession(*client_streams) as client:
            await client.initialize()
            yield client
        tasks.cancel_scope.cancel()


@pytest.mark.asyncio
async def test_mcp_tool_discovery(tmp_path):
    async with _mcp_session(tmp_path) as client:
        listing = (await client.list_tools()).tools
        invalid = await client.call_tool(
            "export_format", {"output_path": "model.py", "fmt": "step"}
        )
    assert len(listing) == 12
    assert {tool.name for tool in listing} == {
        "build_and_verify",
        "inspect_entities",
        "measure",
        "render_custom_view",
        "export_step",
        "get_human_selection",
        "export_drawing",
        "export_format",
        "inspect_bom",
        "verify_poses",
        "query_geometry",
        "inspect_step",
    }
    for tool in listing:
        assert tool.description.strip()
        schema = tool.input_schema
        Draft202012Validator.check_schema(schema)
        assert schema["type"] == "object"
        assert set(schema.get("required", [])) <= schema.get("properties", {}).keys()
    assert invalid.is_error
    assert "collides" in invalid.content[0].text


@pytest.fixture(params=["toolset", "mcp"])
def call_tool(request, tmp_path):
    if request.param == "toolset":
        toolset = CadToolset(tmp_path)

        async def call(name, **kwargs):
            return getattr(toolset, name)(**kwargs)

        return call

    async def call(name, **kwargs):
        async with _mcp_session(tmp_path) as client:
            response = await client.call_tool(name, kwargs)
        assert not response.is_error, response.content
        assert response.structured_content == json.loads(response.content[0].text)
        return response.structured_content

    return call


@pytest.mark.asyncio
async def test_export_drawings(tmp_path, call_tool):
    (tmp_path / "model.py").write_text(_FILLETED_BOX)
    svg = await call_tool(
        "export_drawing", output_path="out/box.svg", title="Filleted box"
    )
    dxf = await call_tool(
        "export_drawing",
        output_path="out/top.dxf",
        view="top",
        include_hidden=False,
        section_plane={"origin": [0, 0, 3], "normal": [0, 0, 1]},
    )
    assert svg["ok"] and svg["view"] == "3view" and svg["edge_count"] > 0
    assert dxf["ok"] and dxf["view"] == "top" and dxf["edge_count"] > 0
    svg_root = ElementTree.parse(svg["output_path"]).getroot()
    assert svg_root.tag.endswith("}svg")
    assert "Filleted box" in "".join(svg_root.itertext())
    dxf_text = Path(dxf["output_path"]).read_text()
    assert "AC1015" in dxf_text and "ENTITIES" in dxf_text


@pytest.mark.asyncio
async def test_export_formats(tmp_path, call_tool):
    (tmp_path / "model.py").write_text(_FILLETED_BOX)
    cases = [
        ("shape.stl", {"ascii_mode": True, "linear_deflection": 0.1}, b"solid"),
        ("shape.brep", {}, b"CASCADE Topology"),
        (
            "shape.step",
            {"fmt": "step", "schema": "AP242DIS"},
            b"AP242_MANAGED_MODEL_BASED_3D_ENGINEERING",
        ),
    ]
    for filename, options, marker in cases:
        result = await call_tool("export_format", output_path=filename, **options)
        assert result["ok"] and result["body_count"] == 1
        output = Path(result["output_path"])
        assert output == tmp_path / filename
        assert marker in output.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["toolset", "mcp"])
async def test_writer_and_step_paths_are_workspace_scoped(tmp_path, transport):
    workspace = tmp_path / "work"
    workspace.mkdir()
    source = workspace / "model.py"
    source.write_text(_SIMPLE_BOX)
    external = tmp_path / "external.step"
    external.write_text("untouched")
    tools = CadToolset(workspace)
    (workspace / "outside").symlink_to(tmp_path, target_is_directory=True)
    (workspace / "source-link").symlink_to(source)
    os.link(source, workspace / "source-hardlink")
    os.link(external, workspace / "external-hardlink")
    (workspace / "scene.bin").symlink_to(external)
    (workspace / ".cad-cache").symlink_to(tmp_path, target_is_directory=True)

    async with _mcp_session(workspace) as client:

        async def reject(tool, message, **kwargs):
            if transport == "toolset":
                with pytest.raises(ValueError, match=message):
                    getattr(tools, tool)(**kwargs)
            else:
                response = await client.call_tool(tool, kwargs)
                assert response.is_error
                assert message in json.loads(response.content[0].text)["error"]

        writers = {
            "export_drawing": {},
            "export_format": {"fmt": "step"},
            "export_step": {},
            "render_custom_view": {"camera": {"preset": "iso"}},
        }
        for name in ("../external.step", str(external), "outside/external.step"):
            for writer, options in writers.items():
                await reject(
                    writer, "inside the workspace", output_path=name, **options
                )
            await reject("inspect_step", "inside the workspace", step_path=name)
        for writer, options in writers.items():
            for alias in ("model.py", "source-link", "source-hardlink"):
                await reject(writer, "collides", output_path=alias, **options)
            await reject(
                writer, "without hard links", output_path="external-hardlink", **options
            )
        await reject("export_format", "inside the workspace", output_path="scene.gltf")
        await reject(
            "render_custom_view", "inside the workspace", camera={"preset": "iso"}
        )
    assert source.read_text() == _SIMPLE_BOX
    assert external.read_text() == "untouched"
    assert not (workspace / "scene.gltf").exists()
    assert not (tmp_path / "custom_view.png").exists()


@pytest.mark.asyncio
async def test_legacy_writers_accept_workspace_destinations(tmp_path, call_tool):
    (tmp_path / "model.py").write_text(_SIMPLE_BOX)
    step = await call_tool("export_step", output_path="out/box.step")
    assert step["ok"] and step["roundtrip_valid"]
    assert Path(step["output_path"]) == tmp_path / "out/box.step"
    assert Path(step["output_path"]).read_bytes().startswith(b"ISO-10303-21")

    view = await call_tool("render_custom_view", camera={"preset": "iso"})
    assert view["ok"]
    assert Path(view["image_path"]) == tmp_path / ".cad-cache/custom_view.png"
    with Image.open(view["image_path"]) as image:
        assert image.format == "PNG"
        assert image.size == (view["width"], view["height"])


@pytest.mark.asyncio
async def test_failed_step_verification_preserves_existing_file(tmp_path, call_tool):
    source = _SIMPLE_BOX + "RESULT = RESULT.union(RESULT.translate(20, 0, 0))\n"
    (tmp_path / "model.py").write_text(source)
    output = tmp_path / "box.step"
    output.write_text("previous export")
    result = await call_tool("export_step", output_path=output.name)
    assert not result["ok"] and not result["roundtrip_valid"]
    assert output.read_text() == "previous export"


def test_step_worker_rechecks_destination_after_model_load(tmp_path):
    source = tmp_path / "model.py"
    code = _SIMPLE_BOX + (
        "from pathlib import Path\nPath('alias.step').symlink_to(__file__)\n"
    )
    source.write_text(code)
    with pytest.raises(RuntimeError, match="collides"):
        CadToolset(tmp_path).export_step("alias.step")
    assert source.read_text() == code
    assert (tmp_path / "alias.step").is_symlink()


@pytest.mark.asyncio
async def test_inspect_bom(tmp_path, call_tool):
    (tmp_path / "model.py").write_text(_MATERIAL_MODEL)
    result = await call_tool("inspect_bom", format="csv")
    bom = result["bom"]
    assert bom["assembly_name"] == "hardware"
    assert bom["total_parts"] == 3 and bom["unique_parts"] == 2
    plate_volume = 10 * 8 * 4 - math.pi * 4
    plate_mass = plate_volume * dsl.AL_6061.density_g_mm3
    pin_mass = math.pi * 2**2 * 5 * dsl.STEEL_304.density_g_mm3
    total_mass = 2 * plate_mass + pin_mass
    items = {item["material"]: item for item in bom["items"]}
    assert items[dsl.AL_6061.name]["quantity"] == 2
    assert items[dsl.STEEL_304.name]["quantity"] == 1
    assert bom["total_mass_g"] == pytest.approx(total_mass)
    rows = {row["material"]: row for row in csv.DictReader(result["csv"].splitlines())}
    assert rows[dsl.AL_6061.name]["quantity"] == "2"
    assert rows[dsl.STEEL_304.name]["quantity"] == "1"

    mass = result["mass_properties"]
    assert mass["total_mass_g"] == pytest.approx(total_mass)
    center_x = (2 * plate_mass * 5 + pin_mass * 20) / total_mass
    center_y = plate_mass * (4 + 16) / total_mass
    center_z = (2 * plate_mass * 2 + pin_mass * 2.5) / total_mass
    assert mass["center_of_mass"] == pytest.approx([center_x, center_y, center_z])
    # The off-diagonal XY term comes from the parallel-axis translation of the symmetric parts.
    expected_xy = -sum(
        m * (x - center_x) * (y - center_y)
        for m, x, y in ((plate_mass, 5, 4), (plate_mass, 5, 16), (pin_mass, 20, 0))
    )
    assert mass["inertia_tensor_g_mm2"][0][1] == pytest.approx(expected_xy)
    result_json = await call_tool("inspect_bom", params_override={"plates": 1})
    assert result_json["bom"]["total_parts"] == 2
    assert "csv" not in result_json


@pytest.mark.asyncio
async def test_verify_poses(tmp_path, call_tool):
    (tmp_path / "model.py").write_text(_POSE_MODEL)
    result = await call_tool(
        "verify_poses",
        poses=["open", "colliding"],
        exclude_adjacent=False,
        min_clearance=0.5,
    )
    assert not result["passed"]
    opened, colliding = result["results"]
    assert opened["pose_name"] == "open" and opened["passed"]
    assert opened["joint_values"] == {"hinge": 0}
    assert colliding["pose_name"] == "colliding" and not colliding["passed"]
    assert colliding["joint_values"] == {"hinge": 180}
    assert colliding["interferences"][0]["overlap_volume"] == pytest.approx(20)
    assert colliding["clearance_violations"][0]["min_distance"] == pytest.approx(0)
    custom = await call_tool("verify_poses", poses={"custom": {"hinge": 0}})
    assert custom["passed"] and custom["results"][0]["pose_name"] == "custom"


@pytest.mark.asyncio
async def test_verify_multi_axis_poses(tmp_path, call_tool):
    (tmp_path / "model.py").write_text(_MULTI_AXIS_POSE_MODEL)
    named = await call_tool("verify_poses", poses=["tilted"])
    assert named["passed"]
    assert named["results"][0]["joint_values"] == {
        "cyl": [30, 4],
        "ball": [15, -20, 25],
    }
    supplied = await call_tool(
        "verify_poses",
        poses={
            "inline": {"cyl": (45, 6), "ball": [12, -34, 56]},
            "short_cyl": {"cyl": [45]},
            "short_ball": {"ball": [12, -34]},
            "outside_limits": {"cyl": [45, 11]},
            "non_numeric": {"ball": [12, -34, "nan"]},
        },
    )
    assert not supplied["passed"]
    inline, short_cyl, short_ball, outside_limits, non_numeric = supplied["results"]
    assert inline["passed"]
    assert inline["joint_values"] == {"cyl": [45, 6], "ball": [12, -34, 56]}
    for result, message in (
        (short_cyl, "expected 2 finite component(s)"),
        (short_ball, "expected 3 finite component(s)"),
        (outside_limits, "outside limits"),
        (non_numeric, "expected 3 finite component(s)"),
    ):
        assert not result["passed"]
        assert message in result["error"]


@pytest.mark.asyncio
async def test_query_geometry(tmp_path, call_tool):
    (tmp_path / "model.py").write_text(_GEOMETRY_MODEL)

    async def query(body, query, **kwargs):
        response = await call_tool("query_geometry", body=body, query=query, **kwargs)
        assert response["body"] == body and response["query"] == query
        return response["result"]

    inertia = await query("box", "principal_inertia")
    assert sorted(inertia["moments"]) == pytest.approx([832, 1280, 1600])
    assert await query("box", "classify_point", point=(4, 3, 2)) == "in"
    assert await query("box", "classify_point", point=(9, 3, 2)) == "out"
    assert await query(
        "pin", "classify_points", points=[(15, 0, 2), (17, 0, 2), (18, 0, 2)]
    ) == ["in", "on", "out"]
    closest = await query("box", "closest_point", point=(4, 3, 9))
    assert closest["distance"] == pytest.approx(5)
    assert closest["point_b"] == pytest.approx([4, 3, 4])

    top = await call_tool(
        "inspect_entities",
        body="pin",
        filter={"normal_axis": "Z", "geom_type": "plane"},
    )
    top_id = top["entities"][0]["id"]
    evaluated = await query("pin", "eval_face", face_id=top_id)
    assert evaluated["point"] == pytest.approx([15, 0, 5])
    assert evaluated["normal"] == pytest.approx([0, 0, 1])
    neighbors = await query("pin", "adjacent_faces", face_id=top_id)
    assert [face["geom_type"] for face in neighbors] == ["cylinder"]
    edges = await query("pin", "face_edges", face_id=top_id)
    assert len(edges) == 1 and edges[0]["geom_type"] == "circle"
    edge_id = edges[0]["id"]
    evaluated_edge = await query("pin", "eval_edge", edge_id=edge_id, t_norm=0.25)
    x, y, z = evaluated_edge["point"]
    assert z == pytest.approx(5)
    assert math.hypot(x - 15, y) == pytest.approx(2)
    assert top_id in {
        face["id"] for face in await query("pin", "edge_faces", edge_id=edge_id)
    }
    chain = await query("pin", "tangent_edges", edge_id=edge_id, angle_tol_deg=2)
    assert {edge["id"] for edge in chain} == {edge_id}


@pytest.mark.asyncio
async def test_inspect_step_without_model(tmp_path, call_tool):
    model = tmp_path / "model.py"
    model.write_text(_MATERIAL_MODEL)
    export = await call_tool(
        "export_format",
        output_path="assembly.step",
        schema="AP242DIS",
        params_override={"plates": 1},
    )
    assert export["ok"]
    model.unlink()
    result = await call_tool("inspect_step", step_path="assembly.step")
    assert result["ok"] and result["body_count"] == 2
    parts = {part["name"]: part for part in result["parts"]}
    assert set(parts) == {"plate", "pin"}
    plate, pin = parts["plate"], parts["pin"]
    assert plate["color"] == pytest.approx([0.2, 0.4, 0.6], abs=1e-5)
    assert pin["color"] == pytest.approx([0.8, 0.2, 0.1], abs=1e-5)
    assert plate["material_name"] == dsl.AL_6061.name
    assert pin["material_name"] == dsl.STEEL_304.name
    assert plate["density_g_cm3"] == pytest.approx(dsl.AL_6061.density_g_cm3)
    assert pin["density_g_cm3"] == pytest.approx(dsl.STEEL_304.density_g_cm3)
    assert plate["group"] == "frame" and pin["group"] == "motion/fasteners"
    assert plate["volume"] == pytest.approx(320 - 4 * math.pi)
    assert pin["volume"] == pytest.approx(2**2 * math.pi * 5)
    assert plate["bbox"]["min_pt"] == pytest.approx([0, 0, 0], abs=1e-6)
    assert plate["bbox"]["max_pt"] == pytest.approx([10, 8, 4])
    assert pin["bbox"]["min_pt"] == pytest.approx([18, -2, 0], abs=1e-6)
    assert pin["bbox"]["max_pt"] == pytest.approx([22, 2, 5])
    assert plate["face_count"] == 7 and plate["edge_count"] >= 14
    assert pin["face_count"] == 3 and pin["edge_count"] == 3
    assert pin["hole_summary"] == []
    [hole] = plate["hole_summary"]
    assert hole["radius"] == pytest.approx(1)
    assert hole["area"] == pytest.approx(8 * math.pi)
    assert abs(hole["axis"][2]) == pytest.approx(1)


@pytest.mark.asyncio
async def test_inspect_step_groups_split_bore_and_excludes_partial_rounds(
    tmp_path, call_tool
):
    (tmp_path / "model.py").write_text(_TRIMMED_CYLINDERS_MODEL)
    await call_tool("export_format", output_path="cylinders.step")
    result = await call_tool("inspect_step", step_path="cylinders.step")
    parts = {part["name"]: part for part in result["parts"]}
    [bore] = parts["split_bore"]["hole_summary"]
    assert bore["radius"] == pytest.approx(1)
    assert bore["area"] == pytest.approx(8 * math.pi)
    assert parts["notch"]["hole_summary"] == []
    assert parts["boss"]["hole_summary"] == []


@pytest.mark.asyncio
async def test_inspect_entities_filters_feature_and_tag(tmp_path, call_tool):
    (tmp_path / "model.py").write_text(_GEOMETRY_MODEL)
    bore = await call_tool(
        "inspect_entities", body="drilled", filter={"feature": "bore"}
    )
    assert bore["count"] == 1 and bore["entities"][0]["geom_type"] == "cylinder"
    machined = await call_tool(
        "inspect_entities", body="drilled", filter={"tag": "machined"}
    )
    assert machined == bore
    edges = await call_tool(
        "inspect_entities",
        body="drilled",
        kind="edge",
        filter={"feature": "bore", "tag": "finished", "geom_type": "circle"},
    )
    assert edges["count"] == 2
    assert all(
        "bore" in edge["features"] and "finished" in edge["tags"]
        for edge in edges["entities"]
    )
    none = await call_tool(
        "inspect_entities", body="box", filter={"feature": "stock", "tag": "machined"}
    )
    assert none["count"] == 0


@pytest.fixture
def drawing_png(tmp_path):
    drawing = tmp_path / "drawing.png"
    Image.new("RGB", (32, 24), "white").save(drawing)
    return drawing


@pytest.fixture
def scripted_agent(tmp_path):
    client = ScriptedLLMClient([_SIMPLE_BOX])
    loop = AgentLoop(
        CadToolset(tmp_path),
        client,
        AgentLoopConfig(max_iterations=1, run_sweep=False, enable_visual_critic=False),
    )
    return loop, client


def test_agent_sends_multimodal_reference(drawing_png, scripted_agent):
    loop, client = scripted_agent
    brief = "Build a bracket from the orthographic drawing"
    result = loop.run(Path("model.py"), brief, reference_images=[drawing_png])
    assert result.ok
    message = client.edit_calls[0]["messages"][0]
    assert message["role"] == "user"
    text, image = message["content"]
    assert text["type"] == "text" and brief in text["text"]
    assert image["type"] == "image_url"
    prefix, encoded = image["image_url"]["url"].split(",", 1)
    assert prefix == "data:image/png;base64"
    assert base64.b64decode(encoded, validate=True) == drawing_png.read_bytes()


def test_run_edit_accepts_svg_reference(tmp_path, drawing_png, scripted_agent):
    svg = tmp_path / "plan.svg"
    svg.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="32mm" height="24mm"/>'
    )
    loop, client = scripted_agent
    result = loop.run_edit(
        Path("model.py"), "Make a box", reference_images=[str(svg), drawing_png]
    )
    assert result["ok"]
    _, note, raster = client.edit_calls[0]["messages"][0]["content"]
    assert note["type"] == "text" and str(svg) in note["text"]
    assert raster == encode_image_content_part(drawing_png)


@pytest.mark.parametrize(
    ("suffix", "exists", "error", "message"),
    [
        (".png", False, FileNotFoundError, "drawing.png"),
        (".svg", False, FileNotFoundError, "drawing.svg"),
        (".pdf", True, ValueError, "Unsupported reference image"),
        (".png", True, ValueError, "Invalid PNG reference image"),
    ],
)
def test_agent_rejects_invalid_reference_before_llm(
    tmp_path, scripted_agent, suffix, exists, error, message
):
    drawing = tmp_path / f"drawing{suffix}"
    if exists:
        drawing.write_text("invalid image contents")
    loop, client = scripted_agent
    with pytest.raises(error, match=message):
        loop.run(Path("model.py"), "Use the drawing", reference_images=[drawing])
    assert not client.edit_calls
    assert not (tmp_path / "model.py").exists()


def test_agent_rejects_truncated_jpeg_before_llm(tmp_path, scripted_agent):
    drawing = tmp_path / "drawing.jpg"
    Image.new("RGB", (256, 256), "white").save(drawing)
    drawing.write_bytes(drawing.read_bytes()[:-100])
    with Image.open(drawing) as image:
        image.verify()
    loop, client = scripted_agent
    with pytest.raises(ValueError, match="Invalid JPEG reference image"):
        loop.run(Path("model.py"), "Use the drawing", reference_images=[drawing])
    assert not client.edit_calls
    assert not (tmp_path / "model.py").exists()


@pytest.mark.parametrize(
    ("ext", "mime"), [(".JPG", "jpeg"), (".jpeg", "jpeg"), (".webp", "webp")]
)
def test_encode_reference_image_formats(tmp_path, ext, mime):
    path = tmp_path / f"reference{ext}"
    Image.new("RGB", (4, 4), "white").save(path)
    part = encode_image_content_part(path)
    assert part["image_url"]["url"].startswith(f"data:image/{mime};base64,")


def test_cli_agent_forwards_repeatable_images(tmp_path, drawing_png, monkeypatch):
    second = tmp_path / "detail.webp"
    Image.new("RGB", (8, 8), "black").save(second)
    client = ScriptedLLMClient([_SIMPLE_BOX])
    monkeypatch.setattr("cad.agent.llm.OpenAICompatibleClient", lambda: client)
    assert (
        cli_main(
            [
                "agent",
                str(tmp_path / "model.py"),
                "--prompt",
                "Use both views",
                "--image",
                str(drawing_png),
                "--image",
                str(second),
                "--no-sweep",
                "--no-visual-critic",
            ]
        )
        == 0
    )
    text, first_image, second_image = client.edit_calls[0]["messages"][0]["content"]
    assert "Use both views" in text["text"]
    assert first_image == encode_image_content_part(drawing_png)
    assert second_image == encode_image_content_part(second)


def test_build_and_critic_diagnostics_include_fallbacks():
    fallback = FallbackReport(
        op="fillet",
        strategy="radius_reduction",
        reason="requested radius failed",
        original_params={"radius": 4},
        applied_params={"radius": 2},
        geometry_changed=True,
    )
    report = BuildReport(
        ok=False,
        stage_reached=2,
        kernel="occt",
        model_path="model.py",
        content_hash="",
        build_time_ms=22,
        params_values={},
        params_schema={},
        bodies=[],
        interferences=[],
        assertions=[],
        artifacts={},
        fallbacks=[fallback],
    )
    diagnostics, _ = _format_build_diagnostics(report)
    assert "Logged Kernel Fallbacks" in diagnostics
    assert fallback.model_dump_json() in diagnostics
    assert _summarize_report_for_critic(report)["fallbacks"] == [fallback.model_dump()]
