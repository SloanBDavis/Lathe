import json
import math
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client
from PIL import Image

from cad.agent.tools import CadToolset, SelectionStore
from cad.runtime.models import BuildReport, SelectionContext

MODEL = """\
from cad.dsl import Assembly, Param, Params, Part

class PARAMS(Params):
    radius = Param(2, min=1, max=4)

def build(p):
    pin = Part.cylinder(p.radius, 10)
    block = Part.box(4, 4, 4).translate(6, -2, 0)
    return Assembly().add("pin", pin).add("block", block).add_instance("slide", block, translate=(3,0,0))
"""


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "model.py").write_text(MODEL)
    return tmp_path


def test_occt_tools(workspace):
    tools = CadToolset(workspace)
    report = BuildReport.model_validate(
        tools.build_and_verify(params_override={"radius": 3})
    )
    assert report.ok and report.kernel == "occt", report.errors
    sheet = Path(report.artifacts["contact_sheet"])
    assert sheet.name == "contact_sheet.png" and sheet.is_file()

    planes = tools.inspect_entities(
        "pin",
        filter={
            "geom_type": "plane",
            "normal_axis": "Z",
            "min_area": 28,
            "max_area": 29,
            "provenance_contains": "model.py:",
        },
    )
    assert planes["count"] == 1
    top = planes["entities"][0]
    assert top["centroid"][2] == pytest.approx(10)
    side = tools.inspect_entities(
        "pin",
        filter={
            "geom_type": "cylinder",
            "radius": 3.01,
            "radius_tol": 0.02,
        },
    )
    assert side["count"] == 1
    assert side["entities"][0]["provenance"] == "model.py:7"
    assert tools.inspect_entities("pin", filter={"radius": 2})["count"] == 0
    assert (
        tools.inspect_entities("pin", "edge", {"geom_type": "circle", "limit": 1})[
            "count"
        ]
        == 1
    )

    gap = tools.measure("pin", "block")
    assert gap["mass_properties"]["volume"] == pytest.approx(90 * math.pi)
    assert gap["mass_properties"]["center_of_mass"] == pytest.approx([0, 0, 5])
    assert gap["min_distance"]["distance"] == pytest.approx(3)
    assert gap["interference"] is None
    collision = tools.measure("block", "slide")
    assert collision["min_distance"]["distance"] == pytest.approx(0)
    assert collision["interference"]["overlap_volume"] == pytest.approx(16)

    view = tools.render_custom_view(
        {"preset": "iso"},
        section_plane={"origin": [0, 0, 5], "normal": [1, 0, 0]},
        highlight_entities=[{"body": "pin", "id": top["id"]}],
        bodies=["pin"],
        output_path="views/detail.png",
    )
    assert view["ok"] and Path(view["image_path"]) == workspace / "views/detail.png"
    with Image.open(view["image_path"]) as image:
        assert image.format == "PNG"
        assert image.size == (view["width"], view["height"])
        image.verify()
    with Image.open(view["image_path"]) as image:
        assert any(
            r > 150 and r > 2 * g and b < 50
            for r, g, b in image.convert("RGB").get_flattened_data()
        )

    step = tools.export_step("parts.step")
    assert step["ok"] and step["roundtrip_valid"]
    assert step["body_count"] == 3 and step["volume_drift_pct"] < 1e-6
    assert Path(step["output_path"]).read_bytes().startswith(b"ISO-10303-21")


def test_selection_shared_across_instances(workspace):
    tools = CadToolset(workspace)
    store = SelectionStore(workspace)
    empty = {"has_selection": False, "selection": None}
    assert tools.get_human_selection() == empty
    face = tools.inspect_entities("pin", filter={"normal_axis": "-Z"})["entities"][0]
    ctx = SelectionContext(
        body="pin",
        kind="face",
        entity_id=face["id"],
        face_signature=face["signature"],
        geom_type=face["geom_type"],
        centroid=face["centroid"],
        provenance=face["provenance"],
    )
    store.set_selection(ctx)
    assert tools.get_human_selection() == {
        "has_selection": True,
        "selection": ctx.model_dump(),
    }
    store.set_selection(None)
    assert tools.get_human_selection() == empty


@pytest.mark.asyncio
async def test_mcp_stdio(workspace):
    server = StdioServerParameters(
        command=sys.executable,
        args=[
            "-c",
            "from pathlib import Path; import sys; from cad.agent.mcp_server import run_mcp_stdio; run_mcp_stdio(Path(sys.argv[1]))",
            str(workspace),
        ],
    )
    async with stdio_client(server) as streams, ClientSession(*streams) as client:
        await client.initialize()
        listing = await client.list_tools()
        assert len(listing.tools) == 6
        assert {t.name for t in listing.tools} == {
            "build_and_verify",
            "inspect_entities",
            "measure",
            "render_custom_view",
            "export_step",
            "get_human_selection",
        }
        selection = await client.call_tool("get_human_selection", {})
        assert not selection.is_error
        assert json.loads(selection.content[0].text) == {
            "has_selection": False,
            "selection": None,
        }
        build = await client.call_tool("build_and_verify", {"path": "model.py"})
        assert not build.is_error, build.content
        report = BuildReport.model_validate_json(build.content[0].text)
        assert report.ok and Path(report.artifacts["contact_sheet"]).is_file()
        assert build.structured_content == report.model_dump(mode="json")
        invalid = await client.call_tool(
            "inspect_entities", {"body": "pin", "kind": "vertex"}
        )
        assert invalid.is_error
