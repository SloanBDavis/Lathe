"""Deterministic DSL fixtures. Dimensions are mm, volume bounds are mm³."""

from math import atan, cos, degrees, isclose, pi, sin, tau
from pathlib import Path
from tempfile import TemporaryDirectory

from cad.dsl import (
    AL_6061,
    STEEL_304,
    Assembly,
    Part,
    Plane,
    Sketch,
    Surface,
    Wire3D,
    Y,
    Z,
    current_context,
    mat4_translate,
)

from .schema import StressCaseSpec, StressCategory
from .verification import (
    bounds,
    check_import,
    check_rail,
    check_stage,
    check_units,
    step_copy,
)

STRESS_CASES: list[StressCaseSpec] = []


def _case(
    category: StressCategory,
    low: float,
    high: float,
    bodies: int = 1,
    *,
    op: str,
    tol=1e-5,
    negative=False,
    mesh_volume_range=None,
):
    def register(build):
        STRESS_CASES.append(
            StressCaseSpec(
                category=category,
                kind="negative_control" if negative else "positive",
                required_operation=op,
                tolerance_mm=tol,
                case_id=build.__name__,
                build=build,
                body_count=bodies,
                volume_range=(low, high),
                mesh_volume_range=mesh_volume_range,
            )
        )
        return build

    return register


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


@_case("hard_booleans", 1499.99, 1500.01, op="union")
def coplanar_union():
    box = Part.box(10, 10, 10)
    return box.union(box.translate(5, 0, 0))


@_case("hard_booleans", 749.99, 750.01, op="cut")
def coplanar_cut():
    return Part.box(10, 10, 10).cut(Part.box(5, 5, 10))


@_case("hard_booleans", 1550, 1572, negative=True, op="union")
def tangent_cylinders():
    cylinder = Part.cylinder(5, 10)
    return cylinder.union(cylinder.translate(10, 0, 0))


@_case("hard_booleans", 0, 1e-6, negative=True, op="intersect")
def tangent_sphere_box():
    # Point contact has no solid common volume. The runner also checks topology.
    return Part.box(10, 10, 10).intersect(Part.sphere(5, (5, 5, 15)))


@_case("hard_booleans", 997, 999.999, op="cut")
def grazing_cut():
    return Part.box(10, 10, 10).cut(Part.cylinder(4, 12).translate(13.9, 5, -1))


@_case("hard_booleans", 994.99, 995.01, op="cut")
def sliver_removal():
    return Part.box(10, 10, 10).cut(Part.box(3, 12, 12).translate(9.95, -1, -1))


@_case("hard_booleans", 999.27, 999.29, op="cut")
def shallow_pocket():
    return Part.box(10, 10, 10).cut(Part.box(6, 6, 1).translate(2, 2, 9.98))


@_case("hard_booleans", 3500, 3800, op="cut")
def stacked_pockets():
    block = Part.box(40, 10, 10)
    for i in range(10):
        block = block.cut(Part.cylinder(2, 5).translate(5 + 3 * i, 5, 8 - i / 5))
    return block


@_case("hard_booleans", 2900, 3000, op="union_cut")
def multi_tool():
    plate = Part.box(24, 18, 6)
    bosses = Part.cylinder(2, 6).translate(3, 3, 5).pattern_grid(4, 3, 6, 6)
    holes = Part.cylinder(1, 14).translate(3, 3, -1).pattern_grid(4, 3, 6, 6)
    return plate.union(*bosses).cut(*holes)


@_case("hard_booleans", 1999.99, 2000.01, op="union")
def glue_shift():
    box = Part.box(10, 10, 10)
    return box.union(box.translate(10, 0, 0), glue="shift")


@_case("hard_booleans", 639.99, 640.01, op="cut")
def exact_boundary_cut():
    return Part.box(10, 10, 10).cut(Part.box(6, 6, 10).translate(2, 2, 0))


@_case("hard_booleans", 6800, 7100, op="cut")
def angled_bores():
    bore = Part.cylinder(3, 50).translate(0, 0, -25)
    return Part.box(20, 20, 20, centered=(True,) * 3).cut(bore, bore.rotate(Y, 55))


@_case("hard_booleans", 1000, 1800, op="cut")
def iso_thread_cut():
    return Part.cylinder(8, 10).cut(
        Part.thread("M8", 12, internal=True).translate(0, 0, -1)
    )


@_case("hard_booleans", 999.99, 1000.01, op="split_union")
def split_reunion():
    left, right = Part.box(10, 10, 10).split(Plane.yz(4))
    return left.union(right)


@_case("fillets_chamfers", 1200, 1599, op="fillet")
def near_collapse_fillet():
    plate = Part.box(20, 20, 4)
    return plate.fillet(plate.edges(), 0.48 * 4)


@_case("fillets_chamfers", 1498.8, 1499.1, op="fillet")
def mixed_vertex():
    step = Part.box(20, 10, 10).cut(Part.box(10, 10, 5).translate(10, 0, 5))
    edges = step.edges().filter(
        lambda e: all(
            a - 1e-5 <= v <= b + 1e-5
            for a, v, b in zip(e.bbox.min_pt, (10, 0, 5), e.bbox.max_pt)
        )
    )
    _require(len(edges) == 3, "Expected three edges at the step")
    return step.fillet(edges, 1)


@_case("fillets_chamfers", 1100, 1333.33, op="fillet")
def four_edge_vertex():
    pyramid = Part.loft([Sketch().rect(20, 20)], end_vertex=(0, 0, 10))
    edges = pyramid.edges().filter(lambda e: e.bbox.max_pt[2] > 9)
    _require(len(edges) == 4, "Expected four apex edges")
    return pyramid.fillet(edges, 1)


def _boss():
    return Part.box(20, 20, 4).union(Part.cylinder(5, 8).translate(10, 10, 3))


@_case("fillets_chamfers", 2165.9, 2166.1, op="fillet")
def seam_fillet():
    part = _boss()
    return part.fillet(part.edges().circular().bottom(), 1.5)


@_case("fillets_chamfers", 3300, 3619, op="fillet_variable")
def variable_fillet():
    half = Part.cylinder(12, 16).cut(Part.box(30, 15, 20).translate(-15, -15, -1))
    return half.fillet_variable(half.edges().circular().top(), 0.5, 3.5)


@_case("fillets_chamfers", 3800, 3969, op="fillet")
def chained_blends():
    part = Part.box(20, 20, 10)
    part = part.fillet(part.edges().parallel_to(Z), 2)
    return part.fillet(part.edges().top(), 1)


@_case("fillets_chamfers", 400, 450, op="chamfer")
def near_limit_chamfer():
    plate = Part.box(20, 10, 4)
    return plate.chamfer(plate.edges().top(), 3.9)


@_case("fillets_chamfers", 1900, 1999, op="chamfer")
def asymmetric_chamfer():
    part = Part.box(20, 10, 10)
    top = part.faces().top().single()
    return part.chamfer([part.edges().top().first()], 1, 3, ref_face=top)


@_case("fillets_chamfers", 2050, 2149, op="chamfer_angle")
def shoulder_chamfer():
    step = _boss()
    return step.chamfer_angle(
        step.edges().top(), 2, 30, ref_face=step.faces().top().single()
    )


@_case("fillets_chamfers", 620, 662, op="chamfer")
def slot_lip():
    part = Part.box(20, 10, 10).cut(Part.box(17.6, 7.6, 12).translate(1.2, 1.2, -1))
    return part.chamfer(part.edges().top().length_lt(19).length_gt(15), 0.9)


@_case("fillets_chamfers", 6361.3, 6361.7, op="fillet")
def embossed_fillet():
    part = Part.cylinder(10, 20).emboss_cylinder(Sketch().rect(6, 6, (0, 10)), 10, 2)
    return part.fillet(
        part.edges().filter(lambda e: 6 < e.centroid[2] < 14 and e.centroid[0] > 11),
        0.4,
    )


def _rounded_box(radius):
    box = Part.box(30, 20, 15)
    return box.fillet(box.edges().parallel_to(Z), radius)


@_case("shells_offsets", 1950, 3000, op="shell")
def filleted_shell():
    part = _rounded_box(4)
    return part.shell(part.faces().top(), 1.5)


def _cast():
    part = Part.extrude(Sketch().rect(30, 20), 15, draft_angle_deg=3)
    return part.shell(part.faces().top(), 2)


@_case("shells_offsets", 2500, 4500, op="shell")
def drafted_shell():
    return _cast()


@_case("shells_offsets", 3897, 3898, op="rib")
def ribbed_housing():
    return _cast().rib(Sketch(Plane.xz()).rect(27, 9, (0, 5.5)), 2)


@_case("shells_offsets", 2000, 3500, op="shell")
def adjacent_openings():
    part = Part.box(30, 20, 15)
    return part.shell([*part.faces().top(), *part.faces().front()], 2)


@_case("shells_offsets", 3000, 4100, op="shell")
def tight_corner_shell():
    part = _rounded_box(3)
    return part.shell(part.faces().top(), 2)


@_case("shells_offsets", 1800, 4000, op="shell")
def outward_shell():
    part = Part.cylinder(10, 10).union(Part.cylinder(7, 10).translate(0, 0, 9))
    return part.shell(part.faces().top(), -1.5)


@_case("shells_offsets", 45.803, 45.806, op="offset_3d")
def collapsing_offset():
    tube = Part.cylinder(10, 10).cut(Part.cylinder(8, 12).translate(0, 0, -1))
    return tube.offset_3d(-0.95)


@_case("shells_offsets", 220, 300, op="thicken")
def nurbs_thicken():
    poles = [[(5 * i, 5 * j, i * j / 2) for j in range(4)] for i in range(4)]
    weights = [[1 + 0.1 * (i == j) for j in range(4)] for i in range(4)]
    return Surface.bspline(poles, weights=weights).thicken(1)


@_case("shells_offsets", 200, 300, op="thicken")
def ruled_thicken():
    def rail(z):
        return Wire3D().move_to(0, 0, z).arc_to((6, 2, z), (12, 0, z))

    return Surface.ruled(rail(0), rail(10)).thicken(2, symmetric=True)


@_case("sweeps_lofts", 50, 120, op="sweep")
def spline_pipe():
    path = Wire3D().spline(
        [(0, 0, 0), (0, 0, 9), (4, 1, 12), (8, 3, 9), (9, 6, 0)], start_tangent=Z
    )
    return Part.sweep(Sketch().circle(1), path)


@_case("sweeps_lofts", 540, 680, op="sweep")
def helical_sweep():
    profile = Sketch(Plane.xz()).rect(2, 2, (8, 0))
    return Part.sweep(
        profile, Wire3D.helix(6, 18, 8), mode="fixed_binormal", binormal=Z
    )


@_case("sweeps_lofts", 500, 800, op="sweep")
def variable_sweep():
    # OCCT accepts a scale law on one section only. Join the two spans at z=10.
    middle = Sketch(Plane.xy(10)).circle(3)
    lower = Part.sweep(
        [Sketch().circle(2), middle], Wire3D().move_to(0, 0, 0).line_to(0, 0, 10)
    )
    upper = Part.sweep(
        middle,
        Wire3D().move_to(0, 0, 10).line_to(0, 0, 20),
        scale_law=[(0, 1), (1, 1.4)],
    )
    return lower.union(upper)


@_case("sweeps_lofts", 85, 95, op="sweep")
def round_corners():
    path = (
        Wire3D()
        .move_to(0, 0, 0)
        .line_to(10, 0, 0)
        .line_to(10, 10, 0)
        .line_to(20, 10, 0)
    )
    return Part.sweep(Sketch(Plane.yz()).circle(1), path, transition="round")


@_case("sweeps_lofts", 600, 960, op="loft")
def round_to_square():
    return Part.loft([Sketch().circle(4), Sketch(Plane.xy(12)).rect(9, 9)])


@_case("sweeps_lofts", 540, 600, op="loft")
def guided_loft():
    guides = [Wire3D().move_to(x, 0, 0).line_to(x, 0, 20) for x in (-3, 3)]
    return Part.loft(
        [Sketch(Plane.xy(z)).circle(3) for z in (0, 10, 20)], guides=guides
    )


# Frustum minus through-bore = 388π mm³. Allow 0.5% for tessellated backends.
@_case("sweeps_lofts", 1213, 1225, op="loft")
def hollow_loft():
    part = Part.loft(
        [Sketch(Plane.xy(z)).circle(r).circle_hole(2) for z, r in [(0, 5), (12, 7)]]
    )
    _require(part.classify_point((0, 0, 6)) == "out", "Loft filled the bore")
    return part


@_case("sweeps_lofts", 188, 189, op="loft")
def apex_loft():
    return Part.loft([Sketch().circle(3)], end_vertex=(0, 0, 20), continuity="g2")


@_case("healing_repair", 1999.99, 2000.01, op="heal")
def unify_faces():
    box = Part.box(10, 10, 10)
    split = box.union(box.translate(10, 0, 0), simplify=False)
    healed = split.heal(unify_same_domain=True)
    _require(len(split.faces()) > len(healed.faces()) == 6, "Coplanar splits remain")
    return healed


@_case("healing_repair", 999.99, 1000.01, op="heal")
def sliver_heal():
    part = Part.box(10, 10, 10)
    sliver = part.chamfer([part.edges().first()], 1e-5)
    healed = sliver.heal(fix_small_faces=True, tolerance=1e-4)
    _require(len(healed.faces()) < len(sliver.faces()), "Sliver still present")
    return healed


@_case("healing_repair", 999.98, 1000.02, op="sew")
def sew_box():
    patches = [
        Surface.planar(Sketch(plane(d)).rect(10, 10))
        for plane in (Plane.xy, Plane.yz, Plane.xz)
        for d in (-5, 5.00001)
    ]
    return Surface.sew_to_solid(patches, tolerance=1e-4).heal(sew=True)


@_case("healing_repair", 1599.99, 1600.01, op="defeature")
def remove_boss():
    part = seam_fillet()
    return part.defeature(part.faces().filter(lambda f: f.centroid[2] > 4.0001))


@_case("healing_repair", 3141, 3142, op="defeature")
def remove_blind_bore():
    tool = Part.cylinder(2, 8, Plane.yz(5)).translate(0, 0, 5)
    part = Part.cylinder(10, 10).cut(tool)
    return part.defeature(part.faces().filter(lambda f: f.centroid[0] > 4))


@_case("healing_repair", 2707, 2708, op="export_import")
def hybrid_roundtrip():
    rail = Part.sweep(
        Sketch(Plane.yz(3)).circle(1, (10, 1.5)),
        Wire3D().move_to(3, 10, 1.5).line_to(27, 10, 1.5),
    )
    part = filleted_shell().union(rail)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        part.export_step(root / "p.step", schema="AP242DIS")
        check_units(root / "p.step")
        part.export_iges(root / "p.igs")
        part.export_brep(root / "p.brep")
        (step,) = Part.import_step(str(root / "p.step")).values()
        (iges,) = Part.import_iges(root / "p.igs").values()
        for fmt, copy in [
            ("STEP", step),
            ("IGES", iges),
            ("BREP", Part.import_brep(root / "p.brep")),
        ]:
            check_import(copy, fmt)
            check_rail(copy)
            _require(
                copy.validate().valid
                and isclose(
                    copy.mass_properties().volume,
                    part.mass_properties().volume,
                    rel_tol=1e-4,
                ),
                f"{fmt} fidelity lost",
            )
    return step


def _no_overlap(model):
    _require(
        not any(i.overlap_volume > 1e-6 for i in model.check_interferences()),
        "Bodies overlap",
    )
    return model


@_case("large_assemblies", 84000, 95000, 36, op="check_interferences")
def flange_stack():
    centers = [(40 * cos(i * tau / 17), 40 * sin(i * tau / 17), 0) for i in range(17)]
    flange = Part.cylinder(50, 6).cut(
        Part.cylinder(16, 6), *[Part.cylinder(2.4, 6).translate(*p) for p in centers]
    )
    model = Assembly().add("base", flange).add_instance("cap", flange, (0, 0, 6))
    bolt = Part.cylinder(2, 16).union(Part.cylinder(4, 3).translate(0, 0, -3))
    nut = Part.cylinder(4, 3).cut(Part.cylinder(2.1, 3)).translate(0, 0, 12)
    for i, p in enumerate(centers):
        model.add_instance(f"bolt{i}", bolt, p).add_instance(f"nut{i}", nut, p)
    return _no_overlap(model)


@_case("large_assemblies", 9000, 10000, 60, op="check_interferences")
def fastener_grid():
    model = Assembly()
    bolt = Part.cylinder(2, 8).union(Part.cylinder(3, 2).translate(0, 0, 8))
    for i, part in enumerate(bolt.pattern_grid(10, 6, 9, 9)):
        model.add_instance(f"bolt{i}", part)
    return _no_overlap(model)


@_case("large_assemblies", 2600, 3500, 2, op="check_clearance")
def meshing_gears():
    points = []
    for i in range(12):
        for offset, r in [(-0.31, 9), (-0.10, 11), (0.10, 11), (0.31, 9)]:
            angle = (i + offset) * tau / 12
            points.append((r * cos(angle), r * sin(angle)))
    gear = Part.extrude(Sketch().polygon(points), 5)
    model = (
        Assembly().add("a", gear).add_instance("b", gear, (20.02, 0, 0), rotate=(Z, 15))
    )
    gap = model.check_clearance("a", "b").distance
    _require(gap <= 0.1, f"Mesh gap {gap} mm")
    return _no_overlap(model)


@_case("large_assemblies", 431, 433, 12, op="verify_poses")
def articulated_chain():
    model = Assembly()
    link = Part.box(9, 2, 2).translate(0, -1, 0)
    for i in range(12):
        model.add_instance(str(i), link, (10 * i, 0, 0))
        if i:
            model.add_revolute_joint(
                f"j{i}", str(i - 1), str(i), axis=Z, origin=(10 * i, 0, 0)
            )
    poses = {str(a): {f"j{i}": a for i in range(1, 12)} for a in (-10, 0, 5, 10)}
    report = model.verify_poses(poses)
    _require(report.passed and len(report.results) == 4, "Chain pose failed")
    return model


@_case("large_assemblies", 1535, 1537, 24, op="export_import")
def material_roundtrip():
    model = Assembly()
    for i, block in enumerate(Part.box(4, 4, 4).pattern_grid(6, 4, 6, 6)):
        model.add(f"item{i}", block.with_material(AL_6061 if i % 2 else STEEL_304))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "materials.step"
        model.export_step(path, schema="AP242DIS")
        check_units(path)
        metadata = current_context().kernel.import_step_metadata(str(path))
        actual = {item.name: item.material_name for item in metadata}
        expected = {name: n.part.material.name for name, n in model.nodes.items()}
        _require(len(metadata) == 24 and actual == expected, "XCAF material mismatch")
        copies = Part.import_step(str(path))
        _require(copies.keys() == expected.keys(), "Imported instance IDs")
        for i in range(24):
            name = f"item{i}"
            block = copies[name]
            check_import(block, name)
            lo = (6 * (i % 6), 6 * (i // 6), 0)
            bounds(block, lo, tuple(v + 4 for v in lo), 1e-5)
            _require(abs(block.mass_properties().volume - 64) < 1e-5, name)
    return model


@_case("large_assemblies", 1235, 1237, 82, op="check_interferences")
def instanced_pairs():
    sub = (
        Assembly()
        .add("block", Part.box(3, 3, 3))
        .add_instance("pin", Part.cylinder(1, 1), (1.5, 1.5, 4))
    )
    model = Assembly()
    for i in range(41):
        model.add_subassembly(str(i), sub, mat4_translate(i * 5, 0, 0))
    _require(
        not model.check_interferences(clearance_tol=0.99), "Clearance under 0.99 mm"
    )
    return model


@_case("hard_booleans", 15999.99999, 15999.999999, op="cut", tol=1e-7)
def grazing_skew_cutter():
    tool = (
        Part.cylinder(5, 80)
        .translate(0, 0, -40)
        .rotate(Y, 90 - degrees(atan(1e-6)))
        .rotate(Z, 27)
    )
    return Part.box(40, 40, 10).cut(tool.translate(20, 20, 15))


@_case("hard_booleans", 41000, 42000, op="cut", tol=1e-8)
def kissing_cross_bores():
    tool = Part.cylinder(5, 60).translate(0, 0, -30).rotate(Y, 90)
    return Part.box(40, 40, 30).cut(
        tool.translate(20, 20, 10), tool.rotate(Z, 63).translate(20, 20, 19.999999)
    )


@_case(
    "hard_booleans",
    9245.20,
    9245.22,
    mesh_volume_range=(9243.31, 9243.32),
    op="union_cut",
    tol=1e-6,
)
def four_pad_chain():
    plate = Part.box(42, 24, 8)
    holes = []
    for i in range(4):
        x = 6 + 9.9999 * i
        plate = plate.union(Part.cylinder(5, 6).translate(x, 12, 7.9999))
        holes.append(Part.cylinder(2, 18).translate(x, 12, -1))
    return plate.cut(*holes)


@_case("hard_booleans", 15999.9995, 15999.9997, op="cut", tol=1e-8)
def tilted_kissing_face():
    tool = (
        Part.box(60, 60, 6)
        .translate(-30, -30, 0)
        .rotate(Y, degrees(atan(1e-6 / 20)))
        .rotate(Z, 17)
    )
    return Part.box(40, 40, 10).cut(tool.translate(20, 20, 10))


@_case("hard_booleans", 500 * pi - 4e-8, 500 * pi - 2e-8, op="union", tol=1e-8)
def near_tangent_union():
    a = Part.cylinder(5, 10)
    return a.union(a.translate(9.999999, 0, 0))


@_case("fillets_chamfers", 4460, 4480, op="fillet", tol=1e-8)
def competing_roots():
    p = Part.box(32, 20, 5).union(
        *(Part.cylinder(5, 9).translate(x, 10, 4) for x in (10, 22.000001))
    )
    return p.fillet(p.edges().circular().bottom(), 1)


@_case("fillets_chamfers", 546, 547, op="chamfer", tol=1e-8)
def paired_lip_chamfers():
    p = Part.box(20, 10, 10).cut(Part.box(18, 8, 12).translate(1, 1, -1))
    return p.chamfer(p.edges().top(), 0.499999)


@_case("fillets_chamfers", 405, 406, op="chamfer", tol=1e-6)
def collapsing_side():
    p = Part.box(20, 10, 4)
    return p.chamfer(p.edges().top(), 3.9999)


@_case("fillets_chamfers", 850, 951, op="fillet", tol=1e-5)
def valence_five():
    base = Sketch().polygon(
        [(10 * cos(tau * i / 5), 10 * sin(tau * i / 5)) for i in range(5)]
    )
    p = Part.loft([base], end_vertex=(0.0001, 0, 12))
    return p.fillet(p.edges().filter(lambda e: e.bbox.max_pt[2] > 11), 1.2)


@_case("fillets_chamfers", 2150, 2250, op="fillet", tol=1e-8)
def nearly_coincident_radii():
    p = Part.box(20, 20, 6)
    p = p.fillet(p.edges().parallel_to(Z), 3)
    return p.fillet(p.edges().top(), 2.999999)


@_case("shells_offsets", 3540.494, 3540.496, op="shell", tol=1e-7)
def exhausted_round():
    p = _rounded_box(2.00001)
    return p.shell(p.faces().top(), 2)


@_case("shells_offsets", 3000, 5000, op="shell", tol=1e-7)
def thin_concave_return():
    p = Part.box(30, 20, 12).cut(Part.box(12, 10, 14).translate(9, 4.00001, -1))
    return p.shell(p.faces().top(), 2)


@_case("shells_offsets", 4000, 7500, op="shell", tol=1e-8)
def pocket_against_wall():
    tool = Part.box(16, 10, 9).translate(7, 5, 7)
    p = Part.box(30, 20, 15).cut(tool.fillet(tool.edges().parallel_to(Z), 2))
    return p.shell(p.faces().bottom(), 2.499999)


@_case("shells_offsets", 9.07039, 9.07042, op="offset_3d", tol=1e-5)
def eccentric_erosion():
    p = Part.cylinder(10, 10).cut(Part.cylinder(8, 12).translate(0.019, 0, -1))
    return p.offset_3d(-0.99)


@_case("sweeps_lofts", 280, 281, op="sweep", tol=1e-8)
def hairpin():
    path = (
        Wire3D()
        .move_to(0, 0, 0)
        .line_to(0, 0, 8)
        .arc_to((2, 0, 10), (4, 0, 8))
        .line_to(4, 0, 0)
    )
    return Part.sweep(Sketch().circle(1.999999), path)


@_case("sweeps_lofts", 226.18, 226.21, op="sweep", tol=1e-7)
def tight_flat_wire():
    return Part.sweep(
        Sketch(Plane.xz()).rect(2, 2, (3, 0)),
        Wire3D.helix(2.00001, 6.00003, 3),
        mode="fixed_binormal",
        binormal=Z,
    )


@_case("sweeps_lofts", 400, 1500, op="loft", tol=1e-8)
def mismatched_sections():
    return Part.loft(
        [
            Sketch().rect(14, 10),
            Sketch(Plane.xy(10)).circle(3),
            Sketch(Plane.xy(18)).rect(0.000002, 0.000001),
        ]
    )


@_case("healing_repair", 3943.34, 3943.36, op="step_fillet", tol=1e-8)
def split_stock():
    box = Part.box(20, 20, 5)
    p = step_copy(box.union(box.translate(19.999999, 0, 0), simplify=False), "stock")
    return p.fillet(p.edges().top(), 1.5)


@_case("healing_repair", 8700, 8800, op="step_cut_fillet", tol=1e-6)
def nozzle_seam():
    c = Part.cylinder(12, 10)
    p = step_copy(c.union(c.translate(0, 0, 9.9999), simplify=False), "nozzle")
    p = p.cut(
        Part.cylinder(2, 30).translate(0, 0, -15).rotate(Y, 90).translate(0, 0, 10)
    )
    edges = p.edges().filter(
        lambda e: (
            e.centroid[0] > 11
            and 7 < e.centroid[2] < 13
            and e.bbox.max_pt[1] - e.bbox.min_pt[1] > 0.001
        )
    )
    return p.fillet(edges, 0.4)


@_case("healing_repair", 968.57, 968.61, op="step_cut_heal", tol=1e-7)
def sewn_casting():
    patches = [
        Surface.planar(Sketch(plane(d)).rect(10, 10))
        for plane in (Plane.xy, Plane.yz, Plane.xz)
        for d in (-5, 5.00004)
    ]
    p = step_copy(Surface.sew_to_solid(patches, tolerance=0.0001), "casting")
    p = p.cut(Part.cylinder(1, 12).translate(3.99999, 0, -6))
    check_stage(p, "cut")
    return p.heal(sew=True, tolerance=0.00001)
