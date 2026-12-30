"""Deterministic DSL fixtures. Dimensions are mm, volume bounds are mm³."""

from math import cos, isclose, sin, tau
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

STRESS_CASES: list[StressCaseSpec] = []


def _case(category: StressCategory, low: float, high: float, bodies: int = 1):
    def register(build):
        STRESS_CASES.append(
            StressCaseSpec(
                category=category,
                case_id=build.__name__,
                build=build,
                body_count=bodies,
                volume_range=(low, high),
            )
        )
        return build

    return register


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


@_case("hard_booleans", 1499.99, 1500.01)
def coplanar_union():
    box = Part.box(10, 10, 10)
    return box.union(box.translate(5, 0, 0))


@_case("hard_booleans", 749.99, 750.01)
def coplanar_cut():
    return Part.box(10, 10, 10).cut(Part.box(5, 5, 10))


@_case("hard_booleans", 1550, 1572)
def tangent_cylinders():
    cylinder = Part.cylinder(5, 10)
    return cylinder.union(cylinder.translate(10, 0, 0))


@_case("hard_booleans", 0, 1e-6)
def tangent_sphere_box():
    # Point contact has no solid common volume. The runner also checks topology.
    return Part.box(10, 10, 10).intersect(Part.sphere(5, (5, 5, 15)))


@_case("hard_booleans", 997, 999.999)
def grazing_cut():
    return Part.box(10, 10, 10).cut(Part.cylinder(4, 12).translate(13.9, 5, -1))


@_case("hard_booleans", 994.99, 995.01)
def sliver_removal():
    return Part.box(10, 10, 10).cut(Part.box(3, 12, 12).translate(9.95, -1, -1))


@_case("hard_booleans", 999.27, 999.29)
def shallow_pocket():
    return Part.box(10, 10, 10).cut(Part.box(6, 6, 1).translate(2, 2, 9.98))


@_case("hard_booleans", 3500, 3800)
def stacked_pockets():
    block = Part.box(40, 10, 10)
    for i in range(10):
        block = block.cut(Part.cylinder(2, 5).translate(5 + 3 * i, 5, 8 - i / 5))
    return block


@_case("hard_booleans", 2900, 3000)
def multi_tool():
    plate = Part.box(24, 18, 6)
    bosses = Part.cylinder(2, 6).translate(3, 3, 5).pattern_grid(4, 3, 6, 6)
    holes = Part.cylinder(1, 14).translate(3, 3, -1).pattern_grid(4, 3, 6, 6)
    return plate.union(*bosses).cut(*holes)


@_case("hard_booleans", 1999.99, 2000.01)
def glue_shift():
    box = Part.box(10, 10, 10)
    return box.union(box.translate(10, 0, 0), glue="shift")


@_case("hard_booleans", 639.99, 640.01)
def exact_boundary_cut():
    return Part.box(10, 10, 10).cut(Part.box(6, 6, 10).translate(2, 2, 0))


@_case("hard_booleans", 6800, 7100)
def angled_bores():
    bore = Part.cylinder(3, 50).translate(0, 0, -25)
    return Part.box(20, 20, 20, centered=(True,) * 3).cut(bore, bore.rotate(Y, 55))


@_case("hard_booleans", 1000, 1800)
def iso_thread_cut():
    return Part.cylinder(8, 10).cut(
        Part.thread("M8", 12, internal=True).translate(0, 0, -1)
    )


@_case("hard_booleans", 999.99, 1000.01)
def split_reunion():
    left, right = Part.box(10, 10, 10).split(Plane.yz(4))
    return left.union(right)


@_case("fillets_chamfers", 1200, 1599)
def near_collapse_fillet():
    plate = Part.box(20, 20, 4)
    return plate.fillet(plate.edges(), 0.48 * 4)


@_case("fillets_chamfers", 1400, 1600)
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


@_case("fillets_chamfers", 1100, 1333.33)
def four_edge_vertex():
    pyramid = Part.loft([Sketch().rect(20, 20)], end_vertex=(0, 0, 10))
    edges = pyramid.edges().filter(lambda e: e.bbox.max_pt[2] > 9)
    _require(len(edges) == 4, "Expected four apex edges")
    return pyramid.fillet(edges, 1)


def _boss():
    return Part.box(20, 20, 4).union(Part.cylinder(5, 8).translate(10, 10, 3))


@_case("fillets_chamfers", 2150, 2250)
def seam_fillet():
    part = _boss()
    return part.fillet(part.edges().circular().bottom(), 1.5)


@_case("fillets_chamfers", 3300, 3619)
def variable_fillet():
    half = Part.cylinder(12, 16).cut(Part.box(30, 15, 20).translate(-15, -15, -1))
    return half.fillet_variable(half.edges().circular().top(), 0.5, 3.5)


@_case("fillets_chamfers", 3800, 3969)
def chained_blends():
    part = Part.box(20, 20, 10)
    part = part.fillet(part.edges().parallel_to(Z), 2)
    return part.fillet(part.edges().top(), 1)


@_case("fillets_chamfers", 400, 450)
def near_limit_chamfer():
    plate = Part.box(20, 10, 4)
    return plate.chamfer(plate.edges().top(), 3.9)


@_case("fillets_chamfers", 1900, 1999)
def asymmetric_chamfer():
    part = Part.box(20, 10, 10)
    top = part.faces().top().single()
    return part.chamfer([part.edges().top().first()], 1, 3, ref_face=top)


@_case("fillets_chamfers", 2050, 2149)
def shoulder_chamfer():
    step = _boss()
    return step.chamfer_angle(
        step.edges().top(), 2, 30, ref_face=step.faces().top().single()
    )


@_case("fillets_chamfers", 620, 662)
def slot_lip():
    part = Part.box(20, 10, 10).cut(Part.box(17.6, 7.6, 12).translate(1.2, 1.2, -1))
    return part.chamfer(part.edges().top().length_lt(19).length_gt(15), 0.9)


@_case("fillets_chamfers", 6300, 6500)
def embossed_fillet():
    part = Part.cylinder(10, 20).emboss_cylinder(Sketch().rect(6, 6, (0, 10)), 10, 2)
    return part.fillet(
        part.edges().filter(lambda e: 6 < e.centroid[2] < 14 and e.centroid[0] > 11),
        0.4,
    )


def _rounded_box(radius):
    box = Part.box(30, 20, 15)
    return box.fillet(box.edges().parallel_to(Z), radius)


@_case("shells_offsets", 1950, 3000)
def filleted_shell():
    part = _rounded_box(4)
    return part.shell(part.faces().top(), 1.5)


def _cast():
    part = Part.extrude(Sketch().rect(30, 20), 15, draft_angle_deg=3)
    return part.shell(part.faces().top(), 2)


@_case("shells_offsets", 2500, 4500)
def drafted_shell():
    return _cast()


@_case("shells_offsets", 3000, 4800)
def ribbed_housing():
    return _cast().rib(Sketch(Plane.xz()).rect(27, 9, (0, 5.5)), 2)


@_case("shells_offsets", 2000, 3500)
def adjacent_openings():
    part = Part.box(30, 20, 15)
    return part.shell([*part.faces().top(), *part.faces().front()], 2)


@_case("shells_offsets", 3000, 4100)
def tight_corner_shell():
    part = _rounded_box(3)
    return part.shell(part.faces().top(), 2)


@_case("shells_offsets", 1800, 4000)
def outward_shell():
    part = Part.cylinder(10, 10).union(Part.cylinder(7, 10).translate(0, 0, 9))
    return part.shell(part.faces().top(), -1.5)


@_case("shells_offsets", 30, 60)
def collapsing_offset():
    tube = Part.cylinder(10, 10).cut(Part.cylinder(8, 12).translate(0, 0, -1))
    return tube.offset_3d(-0.95)


@_case("shells_offsets", 220, 300)
def nurbs_thicken():
    poles = [[(5 * i, 5 * j, i * j / 2) for j in range(4)] for i in range(4)]
    weights = [[1 + 0.1 * (i == j) for j in range(4)] for i in range(4)]
    return Surface.bspline(poles, weights=weights).thicken(1)


@_case("shells_offsets", 200, 300)
def ruled_thicken():
    def rail(z):
        return Wire3D().move_to(0, 0, z).arc_to((6, 2, z), (12, 0, z))

    return Surface.ruled(rail(0), rail(10)).thicken(2, symmetric=True)


@_case("sweeps_lofts", 50, 120)
def spline_pipe():
    path = Wire3D().spline(
        [(0, 0, 0), (0, 0, 9), (4, 1, 12), (8, 3, 9), (9, 6, 0)], start_tangent=Z
    )
    return Part.sweep(Sketch().circle(1), path)


@_case("sweeps_lofts", 540, 680)
def helical_sweep():
    profile = Sketch(Plane.xz()).rect(2, 2, (8, 0))
    return Part.sweep(
        profile, Wire3D.helix(6, 18, 8), mode="fixed_binormal", binormal=Z
    )


@_case("sweeps_lofts", 500, 800)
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


@_case("sweeps_lofts", 85, 95)
def round_corners():
    path = (
        Wire3D()
        .move_to(0, 0, 0)
        .line_to(10, 0, 0)
        .line_to(10, 10, 0)
        .line_to(20, 10, 0)
    )
    return Part.sweep(Sketch(Plane.yz()).circle(1), path, transition="round")


@_case("sweeps_lofts", 600, 960)
def round_to_square():
    return Part.loft([Sketch().circle(4), Sketch(Plane.xy(12)).rect(9, 9)])


@_case("sweeps_lofts", 540, 600)
def guided_loft():
    guides = [Wire3D().move_to(x, 0, 0).line_to(x, 0, 20) for x in (-3, 3)]
    return Part.loft(
        [Sketch(Plane.xy(z)).circle(3) for z in (0, 10, 20)], guides=guides
    )


# Frustum minus through-bore = 388π mm³. Allow 0.5% for tessellated backends.
@_case("sweeps_lofts", 1213, 1225)
def hollow_loft():
    part = Part.loft(
        [Sketch(Plane.xy(z)).circle(r).circle_hole(2) for z, r in [(0, 5), (12, 7)]]
    )
    _require(part.classify_point((0, 0, 6)) == "out", "Loft filled the bore")
    return part


@_case("sweeps_lofts", 188, 189)
def apex_loft():
    return Part.loft([Sketch().circle(3)], end_vertex=(0, 0, 20), continuity="g2")


@_case("healing_repair", 1999.99, 2000.01)
def unify_faces():
    box = Part.box(10, 10, 10)
    split = box.union(box.translate(10, 0, 0), simplify=False)
    healed = split.heal(unify_same_domain=True)
    _require(len(split.faces()) > len(healed.faces()) == 6, "Coplanar splits remain")
    return healed


@_case("healing_repair", 999.99, 1000.01)
def sliver_heal():
    part = Part.box(10, 10, 10)
    sliver = part.chamfer([part.edges().first()], 1e-5)
    healed = sliver.heal(fix_small_faces=True, tolerance=1e-4)
    _require(len(healed.faces()) < len(sliver.faces()), "Sliver still present")
    return healed


@_case("healing_repair", 999.98, 1000.02)
def sew_box():
    patches = [
        Surface.planar(Sketch(plane(d)).rect(10, 10))
        for plane in (Plane.xy, Plane.yz, Plane.xz)
        for d in (-5, 5.00001)
    ]
    return Surface.sew_to_solid(patches, tolerance=1e-4).heal(sew=True)


@_case("healing_repair", 1599.99, 1600.01)
def remove_boss():
    part = seam_fillet()
    return part.defeature(part.faces().filter(lambda f: f.centroid[2] > 4.0001))


@_case("healing_repair", 3141, 3142)
def remove_blind_bore():
    tool = Part.cylinder(2, 8, Plane.yz(5)).translate(0, 0, 5)
    part = Part.cylinder(10, 10).cut(tool)
    return part.defeature(part.faces().filter(lambda f: f.centroid[0] > 4))


@_case("healing_repair", 2650, 2800)
def hybrid_roundtrip():
    rail = Part.sweep(
        Sketch(Plane.yz(3)).circle(1, (10, 1.5)),
        Wire3D().move_to(3, 10, 1.5).line_to(27, 10, 1.5),
    )
    part = filleted_shell().union(rail)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        part.export_step(root / "p.step", schema="AP242DIS")
        part.export_iges(root / "p.igs")
        part.export_brep(root / "p.brep")
        (step,) = Part.import_step(str(root / "p.step")).values()
        (iges,) = Part.import_iges(root / "p.igs").values()
        for fmt, copy in [
            ("STEP", step),
            ("IGES", iges),
            ("BREP", Part.import_brep(root / "p.brep")),
        ]:
            _require(
                copy.validate().valid
                and isclose(
                    copy.mass_properties().volume,
                    part.mass_properties().volume,
                    rel_tol=1e-4,
                ),
                f"{fmt} fidelity lost",
            )
    return part


def _no_overlap(model):
    _require(
        not any(i.overlap_volume > 1e-6 for i in model.check_interferences()),
        "Bodies overlap",
    )
    return model


@_case("large_assemblies", 84000, 95000, 36)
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


@_case("large_assemblies", 9000, 10000, 60)
def fastener_grid():
    model = Assembly()
    bolt = Part.cylinder(2, 8).union(Part.cylinder(3, 2).translate(0, 0, 8))
    for i, part in enumerate(bolt.pattern_grid(10, 6, 9, 9)):
        model.add_instance(f"bolt{i}", part)
    return _no_overlap(model)


@_case("large_assemblies", 2600, 3500, 2)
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


@_case("large_assemblies", 431, 433, 12)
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


@_case("large_assemblies", 1535, 1537, 24)
def material_roundtrip():
    model = Assembly()
    for i, block in enumerate(Part.box(4, 4, 4).pattern_grid(6, 4, 6, 6)):
        model.add(f"item{i}", block.with_material(AL_6061 if i % 2 else STEEL_304))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "materials.step"
        model.export_step(path, schema="AP242DIS")
        metadata = current_context().kernel.import_step_metadata(str(path))
        actual = {item.name: item.material_name for item in metadata}
        expected = {name: n.part.material.name for name, n in model.nodes.items()}
        _require(len(metadata) == 24 and actual == expected, "XCAF material mismatch")
    return model


@_case("large_assemblies", 1235, 1237, 82)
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
