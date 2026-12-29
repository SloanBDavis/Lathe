from math import pi, sqrt
from pathlib import Path

import pytest

from cad.dsl import Arc2D, Line2D, Part, Plane, Sketch, Spline2D, build_context
from cad.dsl.features import ISO_METRIC_FASTENERS
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel


@pytest.fixture(params=[OcctKernel, ManifoldKernel])
def kernel(request):
    instance = request.param()
    try:
        with build_context(instance):
            yield instance
    finally:
        instance.close()


def volume(part):
    check = part.validate()
    assert check.valid and check.solid_count == 1, check
    return part.mass_properties().volume


def curved(expected, kernel):
    # Manifold approximates circles with 64 chords.
    if isinstance(kernel, ManifoldKernel):
        return pytest.approx(expected, rel=0.002)
    return pytest.approx(expected, abs=1e-5)


def test_hex(kernel):
    hexagon = Sketch().regular_polygon(6, radius=5, circumscribed=True).extrude(1)
    assert hexagon.bbox().size[1] == pytest.approx(10)
    assert volume(hexagon) == pytest.approx(2 * sqrt(3) * 25)
    square = Sketch().regular_polygon(4, 2, center=(4, 3), angle_deg=45).extrude(1)
    assert square.bbox().center == pytest.approx((4, 3, 0.5))
    assert square.bbox().size[0] == pytest.approx(2 * sqrt(2))


@pytest.mark.parametrize(
    "w,h,r,lines",
    [(20, 10, 2, 4), (10, 10, 0, 4), (10, 10, 5, 0), (10, 20, 5, 2), (20, 10, 5, 2)],
)
def test_rounded_rect(kernel, w, h, r, lines):
    profile = Sketch().rounded_rect(w, h, r, center=(1, 3))
    assert sum(isinstance(c, Line2D) for c in profile._curves) == lines
    assert sum(isinstance(c, Arc2D) for c in profile._curves) == (4 if r else 0)
    solid = profile.extrude(5)
    assert volume(solid) == curved(5 * (w * h - (4 - pi) * r**2), kernel)
    if isinstance(kernel, OcctKernel) and r == 2:
        assert len(solid.faces().cylindrical().radius(2)) == 4


def test_mirror_and_holes(kernel):
    plane = Plane.xy(3)
    sketch = (
        Sketch(plane)
        .rect(30, 20, (20, 0))
        .polygon_hole([(10, 0), (14, 0), (10, 4)])
        .slot_hole(8, 2, (22, 0), 90)
        .circle_hole(2, (30, 0))
    )
    mirrored = sketch.mirror("x")
    assert mirrored.plane is plane
    assert volume(mirrored.extrude(1)) == curved(600 - 8 - 12 - 5 * pi, kernel)
    assert mirrored.extrude(1).bbox().center == pytest.approx((-20, 0, 3.5))
    assert sketch.extrude(1).bbox().center == pytest.approx((20, 0, 3.5))
    spline = Sketch().spline([(1, 1), (2, 2), (3, 1)], closed=True)
    assert spline.mirror("y", 2)._curves == [Spline2D(((1, 3), (2, 2), (3, 3)), True)]


def test_acute_offset_bevel(kernel):
    triangle = Sketch().polygon([(0, 0), (100, 0), (0, 1)])
    expanded = triangle.offset(1)
    assert len(expanded._curves) == 4
    assert volume(expanded.extrude(1)) > 50


def test_offset(kernel):
    rect = Sketch(Plane.xz()).rect(20, 10)
    for loop in (rect, rect.mirror()):
        for d in (2, -2):
            expanded = loop.offset(d)
            assert expanded.plane is rect.plane
            assert volume(expanded.extrude(1)) == pytest.approx(
                (20 + 2 * d) * (10 + 2 * d)
            )
    assert volume(Sketch().circle(4).offset(-2).extrude(1)) == curved(4 * pi, kernel)
    triangle = Sketch().polygon([(0, 0), (4, 0), (0, 3)])
    assert volume(triangle.offset(1).extrude(1)) == pytest.approx(24)


@pytest.mark.parametrize(
    "sketch,d",
    [
        (Sketch().rect(10, 10), -5),
        (Sketch().rect(10, 10), -6),
        (Sketch().circle(2), -2),
        (Sketch().slot(10, 2), 1),
        (Sketch().move_to(0, 0).line_to(1, 0).line_to(1, 1).line_to(0, 1), 1),
        (Sketch().polygon([(0, 0), (4, 4), (0, 3), (5, 0)]), 1),
        (
            Sketch().polygon(
                [(0, 0), (6, 0), (6, 6), (4, 6), (4, 2), (2, 2), (2, 6), (0, 6)]
            ),
            1.5,
        ),
    ],
)
def test_invalid_offset(sketch, d):
    with pytest.raises(ValueError):
        sketch.offset(d)


def test_holes(kernel):
    plate = Part.box(30, 30, 12, centered=(True, True, False))

    def removed(result, expected):
        assert 10800 - volume(result) == curved(expected, kernel)

    removed(plate.hole(4), 48 * pi)
    removed(plate.hole(4, 7), 28 * pi)
    removed(plate.counterbore_hole(4, 8, 3), pi * (16 * 3 + 4 * 9))
    removed(
        plate.metric_clearance_hole("M3", head="cbore"), pi * (9 * 3.2 + 1.7**2 * 8.8)
    )
    removed(plate.metric_tapped_hole("M4", depth=8), pi * 1.65**2 * 8)
    removed(plate.metric_clearance_hole("M3", fit="loose"), 12 * pi * 1.8**2)

    # Frustum plus the cylindrical portion below it.
    def sink(r, R, h, depth):
        return pi * ((depth - h) * r**2 + h * (r * r + r * R + R * R) / 3)

    removed(plate.countersink_hole(4, 8, depth=2), sink(2, 4, 2, 2))
    removed(plate.countersink_hole(4, 8), sink(2, 4, 2, 12))
    removed(plate.countersink_hole(4, 8, 60, 9), sink(2, 4, 2 * sqrt(3), 9))
    removed(
        plate.metric_clearance_hole("M3", fit="close", head="csink"),
        sink(1.6, 3.2, 1.6, 12),
    )


def test_side_entry(kernel):
    stock = Part.box(20, 20, 20)
    drilled = stock.hole(4, 6, plane=Plane.yz(20), center=(5, 7))
    remaining = volume(drilled)
    assert 8000 - remaining == curved(24 * pi, kernel)
    for coord, expected in zip(drilled.mass_properties().center_of_mass, (17, 5, 7)):
        assert (80000 - coord * remaining) / (8000 - remaining) == pytest.approx(
            expected, abs=1e-4
        )


def test_grid_and_rib(kernel):
    block = Part.box(2, 2, 2, centered=(True, True, True))
    grid = block.pattern_grid(3, 2, 10, 15)
    assert len(grid) == 6
    for i, p in enumerate(grid):
        assert p.mass_properties().center_of_mass == pytest.approx(
            (10 * (i % 3), 15 * (i // 3), 0)
        )
    assert block.pattern_grid(2, 2, 3, 5, plane=Plane.yz())[
        -1
    ].bbox().center == pytest.approx((0, 3, 5))
    bracket = Part.box(20, 10, 2).union(Part.box(2, 10, 20))
    gusset = Sketch(Plane.xz(5)).polygon([(2, 2), (14, 2), (2, 14)])
    reinforced = bracket.rib(gusset, 2)
    assert volume(reinforced) == pytest.approx(760 + 144)
    assert reinforced.mass_properties().center_of_mass[1] == pytest.approx(5)


def test_invalid_inputs(kernel):
    part = Part.box(10, 10, 10)
    for fn, args in [
        (part.hole, (0,)),
        (part.hole, (2, -1)),
        (part.counterbore_hole, (4, 3, 1)),
        (part.counterbore_hole, (2, 4, 0)),
        (part.counterbore_hole, (2, 4, 3, 3)),
        (part.countersink_hole, (2, 2)),
        (part.countersink_hole, (2, 4, 180)),
        (part.metric_tapped_hole, ("M7",)),
        (part.pattern_grid, (1, 0, 1, 1)),
        (Sketch().regular_polygon, (2, 2)),
        (Sketch().regular_polygon, (3, 0)),
        (Sketch().rounded_rect, (1, 5, 1)),
        (Sketch().mirror, ("z",)),
    ]:
        with pytest.raises(ValueError):
            fn(*args)
    for options in ({"fit": "tight"}, {"head": "other"}):
        with pytest.raises(ValueError):
            part.metric_clearance_hole("M3", **options)


def test_table_and_kernel_independence():
    assert set(ISO_METRIC_FASTENERS) == {
        "M2",
        "M2.5",
        "M3",
        "M4",
        "M5",
        "M6",
        "M8",
        "M10",
        "M12",
    }
    for path in Path("cad/dsl").glob("*.py"):
        src = path.read_text()
        assert (
            "import OCP" not in src
            and "from OCP" not in src
            and "manifold3d" not in src
        ), path


def test_countersink_preserves_raised_step(kernel):
    plate = Part.box(20, 20, 10, centered=(True, True, False))
    step = Part.box(5.9, 20, 3).translate(4.1, -10, 10)
    plane = Plane.xy(10)
    flat = plate.countersink_hole(4, 8, plane=plane)
    stepped = plate.union(step).countersink_hole(4, 8, plane=plane)
    assert volume(plate) - volume(flat) == curved(152 * pi / 3, kernel)
    assert volume(stepped) - volume(flat) == pytest.approx(volume(step), abs=1e-5)


def test_m3_countersink_depth_boundary(kernel):
    plate = Part.box(20, 20, 10, centered=(True, True, False))
    drilled = plate.metric_clearance_hole("M3", head="csink", depth=1.5)
    seat = pi * 1.5 * (3.2**2 + 3.2 * 1.7 + 1.7**2) / 3
    assert volume(plate) - volume(drilled) == curved(seat, kernel)
    with pytest.raises(ValueError, match="too short"):
        plate.metric_clearance_hole("M3", head="csink", depth=1.499999)


def test_through_hole_from_remote_plane(kernel):
    plate = Part.box(20, 20, 10, centered=(True, True, False))
    drilled = plate.hole(2, plane=Plane.xy(50))
    assert volume(plate) - volume(drilled) == curved(10 * pi, kernel)
