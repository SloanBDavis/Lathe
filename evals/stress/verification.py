"""Independent geometry observations, including optional native B-Rep metrology."""

from contextvars import ContextVar
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from cad.dsl import Part, current_context

observations = ContextVar("observations", default=None)


def record(key, value):
    details = observations.get()
    if details is not None:
        details.setdefault(key, []).append(value)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def bounds(p, lo, hi, tol):
    b = p.bbox()
    actual = (*b.min_pt, *b.max_pt)
    record("bounds_mm", actual)
    require(
        all(abs(a - b) <= tol for a, b in zip(actual, (*lo, *hi))),
        f"Envelope {actual} expected {lo}..{hi}",
    )


def sample(p, inside=(), outside=(), tol=1e-8):
    points = [*inside, *outside]
    expected = ["in"] * len(inside) + ["out"] * len(outside)
    actual = p.classify_points(points, tol=tol)
    record("sections", {"points": points, "expected": expected, "actual": actual})
    require(
        actual == expected,
        f"Section mismatch {[(pt, a, b) for pt, a, b in zip(points, actual, expected) if a != b]}",
    )


def check_rail(p):
    sample(p, [(x, 10, 2) for x in (4, 15, 26)], [(15, 10, 2.6), (15, 11.1, 2)])


def check_stage(p, stage):
    report = p.validate()
    volume = p.mass_properties().volume
    record(
        "stages",
        {
            "stage": stage,
            "issues": report.issues,
            "solids": report.solid_count,
            "volume": volume,
        },
    )
    return (
        report.valid
        and report.is_closed_manifold
        and report.solid_count == 1
        and isfinite(volume)
        and volume > 0
    )


def check_import(p, fmt):
    require(check_stage(p, fmt), f"Invalid imported solid {fmt}")


def adaptive(p):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    props = GProp_GProps()
    shape = current_context().kernel._shapes[p.shape_id]
    error = BRepGProp.VolumeProperties_s(shape, props, 1e-10, True)
    record("adaptive", {"volume": props.Mass(), "error": error})
    return props.Mass()


def topology(p, stage):
    from OCP.BRep import BRep_Tool

    from cad.kernel.occt import _subshapes

    shape = current_context().kernel._shapes[p.shape_id]
    faces = _subshapes(shape, "face")
    edges = _subshapes(shape, "edge")
    data = {
        "stage": stage,
        "spans": [
            [b - a for a, b in zip(f.bbox.min_pt, f.bbox.max_pt)] for f in p.faces()
        ],
        "seams": sum(
            BRep_Tool.IsClosed_s(e, f) for f in faces for e in _subshapes(f, "edge")
        ),
        "tolerances": [BRep_Tool.Tolerance_s(x) for x in faces + edges],
    }
    record("topology", data)
    return data


class InvalidFixture(AssertionError):
    """The translator removed the intended challenge before the tested operation."""


def check_units(path):
    if "SI_UNIT(.MILLI.,.METRE.)" not in path.read_text():
        raise InvalidFixture("Expected mm STEP")


def step_copy(p, kind):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "fixture.step"
        p.export_step(path, schema="AP242DIS")
        check_units(path)
        copies = Part.import_step(str(path))
        require(len(copies) == 1, "Expected one STEP solid")
        q = next(iter(copies.values()))
        check_import(q, kind)
        for data in (topology(p, "source"), topology(q, "import")):
            spans = data["spans"]
            if kind == "stock":
                ok = sum(abs(x - 1e-6) < 1e-8 for x, _, _ in spans) == 4
            elif kind == "nozzle":
                ok = data["seams"] >= 3 and any(
                    abs(z - 0.0001) < 1e-6 for _, _, z in spans
                )
            else:
                ok = len(spans) == 6 and max(data["tolerances"]) > 3e-5
            if not ok:
                raise InvalidFixture(f"STEP fixture lost {kind} challenge")
        return q


def verify(spec, p, backend, volume):
    """Check the actual returned part, even when the builder is substituted."""
    from math import cos, pi, radians, sin, sqrt

    key = spec.case_id
    tol = spec.tolerance_mm

    def measure(label, actual, expected, accuracy=tol):
        record(
            "measurements",
            {
                "label": label,
                "actual": actual,
                "expected": expected,
                "tolerance": accuracy,
            },
        )
        require(
            abs(actual - expected) <= accuracy,
            f"{label}: {actual} expected {expected} ± {accuracy}",
        )

    def radii(items, r, count):
        values = [e.radius for e in items if e.radius and abs(e.radius - r) <= tol]
        record("radii_mm", values)
        require(len(values) >= count, f"Expected {count} radii {r}")

    def sections(inside=(), outside=()):
        sample(p, inside, outside, tol)

    if (
        key in ("grazing_skew_cutter", "tilted_kissing_face", "near_tangent_union")
        and backend == "occt"
    ):
        volume = adaptive(p)
    match key:
        case "mixed_vertex":
            sections([(10.2, 5, 5.2)], [(9.9, 0.1, 8), (15, 0.1, 4.9)])
            radii(p.faces(), 1, 3)
        case "seam_fillet":
            sections(
                [
                    (10 + 5.2 * cos(a), 10 + 5.2 * sin(a), 4.2)
                    for a in (0, pi / 2, pi, 3 * pi / 2)
                ],
                [(16, 10, 5)],
            )
            radii(p.edges().circular(), 6.5, 1)
        case "embossed_fillet":
            sections([(11.9, 0, 10)], [(11.99, 0, 7.01), (11.99, 0, 12.99)])
        case "ribbed_housing":
            sections([(x, 0, 6) for x in (-12, 0, 12)], [(0, 1.1, 6), (0, 0, 10.1)])
        case "hybrid_roundtrip":
            check_rail(p)
        case "outward_shell":
            sections([(10.75, 0, 5)], [(9.25, 0, 5)])
            bounds(
                p,
                (-11.5, -11.5, -1.5),
                (11.5, 11.5, 19),
                0.05 if backend == "manifold" else tol,
            )
        case "collapsing_offset" | "eccentric_erosion":
            r, h, d = (
                (9.01, 0.99, 0.019) if key == "eccentric_erosion" else (9.05, 0.95, 0)
            )
            bounds(p, (-r, -r, h), (r, r, 10 - h), tol)
            radii(p.faces(), r, 1)
            radii(p.faces(), 18 - r, 1)
            for sign in (-1, 1):
                inner = d + sign * (18 - r)
                sections(
                    [(inner + sign * 2 * tol, 0, 5)], [(inner - sign * 2 * tol, 0, 5)]
                )
        case "grazing_skew_cutter":
            a = radians(27)

            def groove(u, z):
                return (20 + u * cos(a), 20 + u * sin(a), 10 - z)

            # Integrate the leading circular segment (4/3 sqrt(2r) h^1.5).
            loss = 4 / 3 * sqrt(10) * 1e-9 * (20 / cos(a)) ** 2.5 / 2.5
            measure("groove volume", 16000 - volume, loss, loss * 0.05)
            sections([groove(12, 5e-6), groove(-12, 12.5e-6)], [groove(-12, 11.5e-6)])
        case "kissing_cross_bores":
            sections(
                [(20.01, 20.01, 14.9999995)],
                [(20 + i, 20, 10) for i in (-18, 0, 18)]
                + [
                    (20 + i * cos(radians(63)), 20 + i * sin(radians(63)), 19.999999)
                    for i in (-18, 0, 18)
                ]
                + [(20, 20.001, 14.9999995), (20, 19.999, 14.9999995)],
            )
        case "four_pad_chain":
            # The mesh backend uses regular 64-sided cylinders. Test each
            # lens independently of the accumulated polygon area deficit.
            if backend == "manifold":
                measure(
                    "polygonal pad volume",
                    volume,
                    8064 + 4 * 32 * sin(pi / 32) * (25 * 5.9999 - 4 * 13.9999),
                    0.001,
                )

            for i in range(4):
                x = 6 + 9.9999 * i
                sections(
                    [(x + 3, 12, z) for z in (7.99995, 11)],
                    [(x, 12, z) for z in (1, 8, 13)],
                )
                if i < 3:
                    sections([(x + 4.99995, 12, 11)], [(x + 4.99995, 12.03, 11)])
        case "tilted_kissing_face":
            c, s = cos(radians(17)), sin(radians(17))
            # Integrate x from -y*tan(a) to 20, then y from -20 to 20.
            measure(
                "shave volume",
                16000 - volume,
                5e-8 * 8000 * (c + s * s / (3 * c)),
                800 * tol,
            )
            sections([(2, 20, 9.9999996), (38, 20, 9.999999)], [(38, 20, 9.9999995)])
        case "near_tangent_union":
            x = 9.999999 / 2
            ys = [
                e.centroid[1]
                for e in p.edges()
                if abs(e.centroid[0] - x) < tol
                and e.bbox.max_pt[2] - e.bbox.min_pt[2] > 9
            ]
            require(len(ys) == 2, "Missing neck boundaries")
            measure("neck width", max(ys) - min(ys), 2 * sqrt(25 - x * x))
            measure(
                "lens volume", 500 * pi - volume, 10 * 4 / 3 * sqrt(5) * 1e-9, 1e-10
            )
            sections([(x, 0, 5)])
        case "competing_roots":
            radii(p.edges().circular(), 6, 2)
            sections(
                [(15.2, 10, 5.2), (16.800001, 10, 5.2)], [(16.0000005, 10, 5.000001)]
            )
        case "paired_lip_chamfers":
            measure(
                "rim area",
                sum(f.area_or_length for f in p.faces().top()),
                56 * 2e-6,
                1e-6,
            )
            for x in (0.5, 19.5):
                sections([(x, 5, 9.999999)], [(x - 0.3, 5, 9.75), (x + 0.3, 5, 9.75)])
        case "collapsing_side":
            for z in (0.00005, 0.5, 2, 3.99):
                inset = max(0, z - 0.0001)
                for x, y, dx, dy in [
                    (0, 5, 1, 0),
                    (20, 5, -1, 0),
                    (10, 0, 0, 1),
                    (10, 10, 0, -1),
                ]:
                    sections(
                        [(x + dx * (inset + 2 * tol), y + dy * (inset + 2 * tol), z)],
                        [(x + dx * (inset - 2 * tol), y + dy * (inset - 2 * tol), z)],
                    )
        case "valence_five":
            blends = [f for f in p.faces() if f.geom_type != "plane"]
            require(
                len([f for f in blends if f.centroid[2] < 10]) == 5
                and sum(f.centroid[2] > 10 for f in blends) == 1,
                "Incomplete apex fan",
            )
            sections([(0, 0, 11)], [(0, 0, 11.2)])
        case "nearly_coincident_radii":
            for r in (3, 2.999999):
                radii(p.faces(), r, 4)
            radii(p.edges().top(), 1e-6, 4)
        case "exhausted_round":
            radii(p.faces(), 1e-5, 4)
            sections([(15, 10, 1.999999)], [(15, 10, 2.000001)])
        case "thin_concave_return":
            sections(
                [(15, 1.999999, 8), (15, 2.000011, 8)],
                [(15, 2.000005, 8), (15, 8, 1), (15, 8, 8)],
            )
        case "pocket_against_wall":
            for y in (2.5, 17.5):
                sections([(15, y - 1.2e-6, 12), (15, y + 1.2e-6, 12)], [(15, y, 12)])
            sections([(15, 10, 6.999999)], [(15, 10, 7.000001)])
            radii(p.faces(), 2, 4)
        case "hairpin":
            measure("pipe volume", volume, pi * 1.999999**2 * (16 + 2 * pi), 0.0001)
            sections([(0, 0, 4), (4, 0, 4), (2, 0, 10)], [(2, 0, 4)])
        case "tight_flat_wire":
            measure("screw volume", volume, 72 * pi, 0.001)
            for i in range(3):
                z = (i + 0.5) * 2.00001
                sections(
                    [(-3, 0, z)],
                    [(-3, 0, z + 1.000005), (-4.0001, 0, z), (-1.9999, 0, z)],
                )
        case "mismatched_sections":
            cap = p.faces().top().single()
            measure("cap area", cap.area_or_length, 2e-12, 1e-13)
            # B-Rep bounding boxes can add 1e-7 mm on each side.
            corners = [
                p.eval_edge(e, t).point for e in p.edges_of_face(cap) for t in (0, 1)
            ]
            for axis, width in enumerate((2e-6, 1e-6)):
                coords = [pt[axis] for pt in corners]
                measure("cap span", max(coords) - min(coords), width)
            for edge in p.edges():
                if edge.bbox.max_pt[2] - edge.bbox.min_pt[2] > 1:
                    heights = [p.eval_edge(edge, i / 16).point[2] for i in range(17)]
                    require(
                        heights in (sorted(heights), sorted(heights, reverse=True)),
                        "Folded loft boundary",
                    )
            sections(
                [(6.99, 4.99, 0.001), (2.999, 0, 10), (0, 0, 17.99)],
                [(3.001, 0, 10), (0, 3.001, 10)],
            )
        case "split_stock":
            radii(p.faces(), 1.5, 4)
            sections([(20, 10, 4.9)], [(20, 0.1, 4.9), (0.1, 10, 4.9)])
        case "nozzle_seam":
            for i in range(8):
                y, z = cos(i * pi / 4), sin(i * pi / 4)
                x = sqrt(144 - (2.05 * y) ** 2) - 0.05
                sections(
                    [(-x, 2.05 * y, 10 + 2.05 * z)],
                    [(x, 2.05 * y, 10 + 2.05 * z), (0, 1.99 * y, 10 + 1.99 * z)],
                )
        case "sewn_casting":
            stages = (observations.get() or {}).get("stages", [])
            require(
                all(not st["issues"] and st["solids"] == 1 for st in stages),
                "Invalid intermediate STEP cut",
            )
            sections([(4.999995, 0, 0)], [(3.99999, 0, z) for z in (-4, 0, 4)])
            radii(p.faces(), 1, 1)
    return volume
