"""Tests for T025: 2D HLR projection, pure-Python SVG/DXF export, DXF Sketch import, and CLI."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from cad.dsl import (
    Assembly,
    HlrEdge2D,
    HlrProjection,
    Part,
    Plane,
    Sketch,
    build_context,
    write_dxf,
    write_svg,
)
from cad.kernel.adapters import SmlibKernel
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import KernelError

REPO_ROOT = Path(__file__).resolve().parents[1]
SVG_NS = "{http://www.w3.org/2000/svg}"


def _cad_cmd(*args: str) -> list[str]:
    return [sys.executable, "-m", "cad.cli", *args]


@pytest.fixture
def occt_ctx():
    kernel = OcctKernel()
    try:
        with build_context(kernel) as ctx:
            yield ctx
    finally:
        kernel.close()


def test_capabilities_hlr_flag() -> None:
    occt = OcctKernel()
    manifold = ManifoldKernel()
    try:
        assert occt.capabilities().hlr_projection is True
        assert manifold.capabilities().hlr_projection is False
    finally:
        occt.close()
        manifold.close()


def test_hlr_box_iso_exact_visible_and_hidden_counts(occt_ctx) -> None:
    box = Part.box(10.0, 20.0, 30.0)
    proj = box.project_hlr("iso", include_hidden=True, include_outlines=True)

    assert isinstance(proj, HlrProjection)
    visible = [e for e in proj.edges if e.layer == "visible"]
    hidden = [e for e in proj.edges if e.layer == "hidden"]
    assert len(visible) == 9
    assert len(hidden) == 3
    assert all(e.kind == "line" for e in visible + hidden)
    assert proj.bbox_max[0] > proj.bbox_min[0]
    assert proj.bbox_max[1] > proj.bbox_min[1]


def test_hlr_box_with_through_hole_top_and_front(occt_ctx) -> None:
    plate = Part.box(20.0, 20.0, 10.0).hole(6.0, center=(10.0, 10.0))

    # Top view: visible edges must include exact circle with radius == 3.0
    top_proj = plate.project_hlr("top", include_hidden=True, include_outlines=True)
    vis_circles = [
        e for e in top_proj.edges if e.layer == "visible" and e.kind == "circle"
    ]
    assert len(vis_circles) == 1
    assert vis_circles[0].radius == pytest.approx(3.0, abs=1e-5)
    assert vis_circles[0].center == pytest.approx((10.0, 10.0), abs=1e-5)

    # Front view: hidden edges (including hidden silhouette outline) must include
    # both vertical bore generator lines at x = 7.0 and x = 13.0 spanning z = [0, 10].
    front_proj = plate.project_hlr("front", include_hidden=True, include_outlines=True)
    hidden_vertical_xs: list[float] = []
    for edge in front_proj.edges:
        if edge.layer in ("hidden", "outline_hidden") and edge.kind == "line":
            (x0, y0), (x1, y1) = edge.points
            if abs(x0 - x1) < 1e-4 and abs(abs(y1 - y0) - 10.0) < 1e-3:
                hidden_vertical_xs.append(x0)

    assert any(abs(x - 7.0) < 1e-3 for x in hidden_vertical_xs)
    assert any(abs(x - 13.0) < 1e-3 for x in hidden_vertical_xs)


def test_hlr_cylinder_front_outlines_match_diameter_and_height(occt_ctx) -> None:
    radius = 7.5
    height = 25.0
    cyl = Part.cylinder(radius, height)

    proj = cyl.project_hlr("front", include_hidden=False, include_outlines=True)
    outline_edges = [e for e in proj.edges if e.layer == "outline_visible"]
    assert len(outline_edges) >= 1
    width = proj.bbox_max[0] - proj.bbox_min[0]
    span_h = proj.bbox_max[1] - proj.bbox_min[1]
    assert width == pytest.approx(2.0 * radius, abs=1e-4)
    assert span_h == pytest.approx(height, abs=1e-4)


def test_hlr_smooth_edges_on_filleted_box(occt_ctx) -> None:
    box = Part.box(20.0, 20.0, 10.0)
    filleted = box.fillet(box.edges().parallel_to((0.0, 0.0, 1.0)), 3.0)
    proj = filleted.project_hlr("iso", include_hidden=False, include_smooth=True)
    smooth_edges = [e for e in proj.edges if e.layer == "smooth"]
    assert len(smooth_edges) > 0


def test_hlr_sectioned_hollow_pipe(occt_ctx) -> None:
    outer_r = 12.0
    inner_r = 7.0
    pipe = Part.cylinder(outer_r, 30.0).cut(Part.cylinder(inner_r, 30.0))

    proj = pipe.project_hlr(
        "top",
        include_hidden=False,
        section_plane=Plane.xy(15.0),
    )
    sec_circles = [
        e for e in proj.edges if e.layer == "section" and e.kind == "circle"
    ]
    radii = sorted(e.radius for e in sec_circles if e.radius is not None)
    assert len(radii) == 2
    assert radii[0] == pytest.approx(inner_r, abs=1e-4)
    assert radii[1] == pytest.approx(outer_r, abs=1e-4)


def test_svg_single_and_3view_well_formed(occt_ctx, tmp_path: Path) -> None:
    plate = Part.box(30.0, 20.0, 10.0).hole(6.0, center=(15.0, 10.0)).named("plate")

    single_svg = tmp_path / "single.svg"
    plate.export_svg(single_svg, view="top", include_hidden=True, title="Plate Top")
    root = ET.fromstring(single_svg.read_text(encoding="utf-8"))
    assert root.tag == f"{SVG_NS}svg"
    assert root.attrib["width"].endswith("mm")
    assert root.attrib["height"].endswith("mm")
    assert "viewBox" in root.attrib
    assert root.findall(f".//{SVG_NS}line")
    assert root.findall(f".//{SVG_NS}circle")

    sheet_svg = tmp_path / "sheet_3view.svg"
    plate.export_svg(sheet_svg, view="3view", include_hidden=True, title="Plate 3-View")
    sheet_text = sheet_svg.read_text(encoding="utf-8")
    sheet_root = ET.fromstring(sheet_text)
    assert sheet_root.tag == f"{SVG_NS}svg"
    assert sheet_root.attrib["width"].endswith("mm")
    assert sheet_root.attrib["height"].endswith("mm")

    view_ids = {g.attrib.get("id") for g in sheet_root.findall(f".//{SVG_NS}g")}
    for expected in ("view-top", "view-front", "view-right", "view-iso"):
        assert expected in view_ids

    hidden_groups = [
        g
        for g in sheet_root.findall(f".//{SVG_NS}g")
        if g.attrib.get("class") in ("hidden", "outline_hidden")
    ]
    assert hidden_groups
    assert all("stroke-dasharray" in g.attrib for g in hidden_groups)


def test_dxf_write_and_sketch_roundtrip_slotted_bracket(occt_ctx, tmp_path: Path) -> None:
    # Flat slotted bracket with rounded corners, center slot, and two circular bolt holes.
    thickness = 5.0
    bracket_sketch = (
        Sketch()
        .rounded_rect(60.0, 30.0, 5.0)
        .slot_hole(20.0, 8.0, center=(0.0, 0.0))
        .circle_hole(3.0, center=(-20.0, 0.0))
        .circle_hole(3.0, center=(20.0, 0.0))
    )
    bracket = bracket_sketch.extrude(thickness)
    orig_vol = bracket.mass_properties().volume

    dxf_path = tmp_path / "bracket_top.dxf"
    bracket.export_dxf(dxf_path, view="top", include_hidden=True)
    dxf_text = dxf_path.read_text(encoding="utf-8")

    # Verify AC1015 millimeter header & exact analytic DXF entities.
    lines = [line.strip() for line in dxf_text.splitlines()]
    insunits_idx = lines.index("$INSUNITS")
    assert lines[insunits_idx + 1] == "70"
    assert lines[insunits_idx + 2] == "4"
    assert "LINE" in lines
    assert "ARC" in lines
    assert "CIRCLE" in lines

    # Round-trip import via Sketch.from_dxf and extrude back to solid.
    imported_sketch = Sketch.from_dxf(dxf_path)
    rebuilt = imported_sketch.extrude(thickness)
    check = rebuilt.validate()
    assert check.valid and check.is_closed_manifold
    assert rebuilt.mass_properties().volume == pytest.approx(orig_vol, abs=1e-2)


def test_dxf_lwpolyline_bulge_arcs_and_layer_filter(occt_ctx, tmp_path: Path) -> None:
    # Construct a DXF with a closed LWPOLYLINE slot (bulge = 1.0 semicircles) on layer PROFILE
    # plus a distraction circle on layer IGNORE.
    dxf_content = (
        "0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n"
        "0\nSECTION\n2\nENTITIES\n"
        "0\nLWPOLYLINE\n8\nPROFILE\n90\n4\n70\n1\n"
        "10\n-10.0\n20\n-5.0\n42\n0.0\n"
        "10\n10.0\n20\n-5.0\n42\n1.0\n"
        "10\n10.0\n20\n5.0\n42\n0.0\n"
        "10\n-10.0\n20\n5.0\n42\n1.0\n"
        "0\nCIRCLE\n8\nPROFILE\n10\n0.0\n20\n0.0\n40\n2.0\n"
        "0\nCIRCLE\n8\nIGNORE\n10\n100.0\n20\n100.0\n40\n50.0\n"
        "0\nENDSEC\n0\nEOF\n"
    )
    dxf_path = tmp_path / "bulge_slot.dxf"
    dxf_path.write_text(dxf_content, encoding="utf-8")

    sketch = Sketch.from_dxf(dxf_path, layer="PROFILE", plane=Plane.xy(2.0))
    solid = sketch.extrude(4.0)
    assert solid.validate().valid
    expected_area = 20.0 * 10.0 + math.pi * 5.0**2 - math.pi * 2.0**2
    assert solid.mass_properties().volume == pytest.approx(
        expected_area * 4.0, abs=1e-2
    )
    assert solid.bbox().min_pt[2] == pytest.approx(2.0, abs=1e-4)


def test_assembly_hlr_svg_and_dxf(occt_ctx, tmp_path: Path) -> None:
    base = Part.box(40.0, 20.0, 5.0)
    boss = Part.cylinder(6.0, 12.0)
    asm = (
        Assembly("demo_asm")
        .add("base", base)
        .add_instance("boss", boss, translate=(20.0, 10.0, 5.0))
    )

    proj = asm.project_hlr("front", include_hidden=True)
    assert proj.bbox_max[0] - proj.bbox_min[0] == pytest.approx(40.0, abs=1e-3)
    assert proj.bbox_max[1] - proj.bbox_min[1] == pytest.approx(17.0, abs=1e-3)

    svg_path = tmp_path / "asm.svg"
    asm.export_svg(svg_path, view="3view")
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    assert root.tag == f"{SVG_NS}svg"

    dxf_path = tmp_path / "asm.dxf"
    asm.export_dxf(dxf_path, view="top", include_hidden=False)
    assert "$INSUNITS" in dxf_path.read_text(encoding="utf-8")


def test_write_svg_and_write_dxf_direct_exports(tmp_path: Path) -> None:
    proj = HlrProjection(
        edges=(
            HlrEdge2D("visible", "line", ((0.0, 0.0), (10.0, 0.0))),
            HlrEdge2D("hidden", "line", ((0.0, 5.0), (10.0, 5.0))),
            HlrEdge2D("section", "circle", (), center=(5.0, 5.0), radius=2.0),
        ),
        bbox_min=(0.0, 0.0),
        bbox_max=(10.0, 7.0),
    )
    svg_path = write_svg(proj, tmp_path / "direct.svg", title="Direct <Test>")
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    assert root.tag == f"{SVG_NS}svg"

    dxf_path = write_dxf(proj, tmp_path / "direct.dxf", include_hidden=False)
    dxf_text = dxf_path.read_text(encoding="utf-8")
    assert "SECTION" in dxf_text
    # Ensure hidden entity was omitted when include_hidden=False
    entities_part = dxf_text.split("ENTITIES", 1)[1]
    assert "\nHIDDEN\n" not in entities_part


def test_manifold_and_adapter_project_hlr_unsupported() -> None:
    manifold = ManifoldKernel()
    try:
        box = manifold.make_box(10.0, 10.0, 10.0, Plane.xy())
        with pytest.raises(KernelError) as exc_info:
            manifold.project_hlr([box], (0.0, 0.0, 1.0))
        assert exc_info.value.code == "UNSUPPORTED_OP"
        assert exc_info.value.op == "project_hlr"
    finally:
        manifold.close()

    adapter = SmlibKernel()
    with pytest.raises(KernelError) as exc_info:
        adapter.project_hlr([1], (0.0, 0.0, 1.0))
    assert exc_info.value.code == "UNSUPPORTED_OP"
    assert exc_info.value.op == "project_hlr"


def test_cli_export_drawing_svg_dxf_and_section(tmp_path: Path) -> None:
    model_path = tmp_path / "bracket_model.py"
    model_path.write_text(
        """\
from cad.dsl import Param, Params, Part, Sketch


class PARAMS(Params):
    width = Param(40.0, min=20.0, max=80.0, unit="mm")
    height = Param(24.0, min=12.0, max=50.0, unit="mm")


def build(p: PARAMS) -> Part:
    return (
        Sketch()
        .rounded_rect(p.width, p.height, 4.0)
        .circle_hole(4.0, center=(0.0, 0.0))
        .extrude(10.0)
    )
""",
        encoding="utf-8",
    )

    out_svg = tmp_path / "drawing.svg"
    proc_svg = subprocess.run(
        _cad_cmd(
            "export-drawing",
            str(model_path),
            "--output",
            str(out_svg),
            "--view",
            "3view",
            "--param",
            "width=50",
        ),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc_svg.returncode == 0, proc_svg.stderr
    payload_svg = json.loads(proc_svg.stdout)
    assert payload_svg["ok"] is True
    assert payload_svg["format"] == "svg"
    assert payload_svg["view"] == "3view"
    assert out_svg.is_file() and out_svg.stat().st_size > 100
    svg_root = ET.fromstring(out_svg.read_text(encoding="utf-8"))
    assert svg_root.tag == f"{SVG_NS}svg"

    out_dxf = tmp_path / "drawing_top.dxf"
    proc_dxf = subprocess.run(
        _cad_cmd(
            "export-drawing",
            str(model_path),
            "--output",
            str(out_dxf),
            "--view",
            "top",
            "--no-hidden",
            "--section-z",
            "5.0",
        ),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc_dxf.returncode == 0, proc_dxf.stderr
    payload_dxf = json.loads(proc_dxf.stdout)
    assert payload_dxf["ok"] is True
    assert payload_dxf["format"] == "dxf"
    assert out_dxf.is_file() and out_dxf.stat().st_size > 100
    dxf_text = out_dxf.read_text(encoding="utf-8")
    assert "$INSUNITS" in dxf_text
    assert "SECTION" in dxf_text

    # Collision guard must reject overwriting model.py
    proc_collide = subprocess.run(
        _cad_cmd(
            "export-drawing",
            str(model_path),
            "--output",
            str(model_path),
        ),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_collide.returncode != 0
    assert "collides" in proc_collide.stderr.lower()


# --- F020 Regression Tests (Findings 13-16) ---


def test_dxf_roundtrip_preserves_near_rim_hole(occt_ctx, tmp_path: Path) -> None:
    """F020 Finding 13: Near-rim bore must not be discarded by coarse polygon approximation."""
    disk = Part.cylinder(100.0, 1.0).cut(
        Part.cylinder(1.0, 1.0).translate(98.8, 4.9, 0.0)
    )
    orig_vol = disk.mass_properties().volume

    dxf_path = tmp_path / "near_rim.dxf"
    disk.export_dxf(dxf_path, view="top", include_hidden=False)
    rebuilt = Sketch.from_dxf(dxf_path).extrude(1.0)
    assert rebuilt.validate().valid
    assert rebuilt.mass_properties().volume == pytest.approx(orig_vol, abs=1e-4)


def test_dxf_import_rejects_disconnected_profiles_and_open_chains(
    occt_ctx, tmp_path: Path
) -> None:
    """F020 Finding 14: Disconnected outer profiles or multiple open chains must raise ValueError."""
    two_disks = Part.cylinder(5.0, 1.0).union(
        Part.cylinder(3.0, 1.0).translate(15.0, 0.0, 0.0)
    )
    dxf_path = tmp_path / "two_disks.dxf"
    two_disks.export_dxf(dxf_path, view="top", include_hidden=False)
    with pytest.raises(ValueError, match="disconnected outer profiles"):
        Sketch.from_dxf(dxf_path)

    # Disconnected open line chains must also raise rather than dropping one chain.
    open_dxf = tmp_path / "two_open.dxf"
    open_dxf.write_text(
        "0\nSECTION\n2\nENTITIES\n"
        "0\nLINE\n8\n0\n10\n0\n20\n0\n11\n5\n21\n0\n"
        "0\nLINE\n8\n0\n10\n10\n20\n0\n11\n15\n21\n0\n"
        "0\nENDSEC\n0\nEOF\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disconnected open chains"):
        Sketch.from_dxf(open_dxf)


def test_dxf_import_converts_insunits_and_rejects_unsupported_units(
    tmp_path: Path,
) -> None:
    """F020 Finding 15: Explicit $INSUNITS (e.g. inches=1) must convert to mm; unknown codes fail."""
    inch_dxf = tmp_path / "inches.dxf"
    inch_dxf.write_text(
        "0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n1\n0\nENDSEC\n"
        "0\nSECTION\n2\nENTITIES\n"
        "0\nCIRCLE\n8\n0\n10\n2\n20\n0\n40\n1\n210\n0\n220\n0\n230\n1\n"
        "0\nENDSEC\n0\nEOF\n",
        encoding="utf-8",
    )
    sk = Sketch.from_dxf(inch_dxf)
    assert len(sk._curves) == 1
    c = sk._curves[0]
    assert c.center == pytest.approx((50.8, 0.0), abs=1e-6)
    assert c.radius == pytest.approx(25.4, abs=1e-6)

    bad_units_dxf = tmp_path / "bad_units.dxf"
    bad_units_dxf.write_text(
        "0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n99\n0\nENDSEC\n"
        "0\nSECTION\n2\nENTITIES\n"
        "0\nCIRCLE\n8\n0\n10\n2\n20\n0\n40\n1\n"
        "0\nENDSEC\n0\nEOF\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"\$INSUNITS"):
        Sketch.from_dxf(bad_units_dxf)


def test_dxf_import_negative_extrusion_normal_and_nonplanar_rejection(
    occt_ctx, tmp_path: Path
) -> None:
    """F020 Finding 16: Negative Z extrusion mirrors OCS X; nonplanar entities are rejected."""
    neg_circle_dxf = tmp_path / "neg_circle.dxf"
    neg_circle_dxf.write_text(
        "0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n"
        "0\nSECTION\n2\nENTITIES\n"
        "0\nCIRCLE\n8\n0\n10\n2\n20\n0\n40\n1\n210\n0\n220\n0\n230\n-1\n"
        "0\nENDSEC\n0\nEOF\n",
        encoding="utf-8",
    )
    sk = Sketch.from_dxf(neg_circle_dxf)
    assert len(sk._curves) == 1
    assert sk._curves[0].center == pytest.approx((-2.0, 0.0), abs=1e-6)
    assert sk._curves[0].radius == pytest.approx(1.0, abs=1e-6)

    # Closed LWPOLYLINE with bulge under negative Z extrusion mirrors X and preserves bulge area.
    neg_poly_dxf = tmp_path / "neg_poly.dxf"
    neg_poly_dxf.write_text(
        "0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n"
        "0\nSECTION\n2\nENTITIES\n"
        "0\nLWPOLYLINE\n8\n0\n90\n4\n70\n1\n210\n0\n220\n0\n230\n-1\n"
        "10\n2\n20\n-5\n42\n0\n"
        "10\n12\n20\n-5\n42\n1\n"
        "10\n12\n20\n5\n42\n0\n"
        "10\n2\n20\n5\n42\n0\n"
        "0\nENDSEC\n0\nEOF\n",
        encoding="utf-8",
    )
    poly_solid = Sketch.from_dxf(neg_poly_dxf).extrude(2.0)
    assert poly_solid.validate().valid
    bb = poly_solid.bbox()
    # OCS x in [2, 17] (with bulge semicircle at x=12, r=5 -> max x=17) mirrors to WCS x in [-17, -2].
    assert bb.min_pt[0] == pytest.approx(-17.0, abs=1e-3)
    assert bb.max_pt[0] == pytest.approx(-2.0, abs=1e-3)
    expected_area = 10.0 * 10.0 + 0.5 * math.pi * 5.0**2
    assert poly_solid.mass_properties().volume == pytest.approx(
        expected_area * 2.0, abs=1e-2
    )

    # Nonplanar tilted extrusion normal must raise ValueError.
    tilted_dxf = tmp_path / "tilted.dxf"
    tilted_dxf.write_text(
        "0\nSECTION\n2\nENTITIES\n"
        "0\nCIRCLE\n8\n0\n10\n0\n20\n0\n40\n5\n210\n1\n220\n0\n230\n0\n"
        "0\nENDSEC\n0\nEOF\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nonplanar"):
        Sketch.from_dxf(tilted_dxf)
