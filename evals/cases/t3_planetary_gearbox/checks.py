"""Independent grader for the t3 planetary gearbox case (4:1) and its 5:1 revision.

Expected ratio comes from the LATHE_EXPECTED_RATIO environment variable (4 or 5,
default 4). Bodies are identified by geometry, not by name, so any naming works.
If starter_model_path is given (the agent's own 4:1 model), revision locality is
reported and gated.
"""

import difflib
import itertools
import os
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
from typing import Any

from cad.dsl import Assembly, Part, build_context
from cad.kernel import get_kernel
from cad.runtime.models import BuildReport, PickMap

MODULE = 1.5
SPECS = {
    4: {"sun": 18, "planet": 18, "ring": 54, "bolt_circle_r": 57.375, "flange_d": 126.75},
    5: {"sun": 18, "planet": 27, "ring": 72, "bolt_circle_r": 70.875, "flange_d": 153.75},
}
N_PLANETS = 3
BOLT_COUNT = 6
BOLT_HOLE_R = 2.25
INPUT_SHAFT_R = 5.0
OUTPUT_SHAFT_R = 6.0
OVERLAP_TOL = 1.0  # mm^3
MESH_GAP_MAX = 0.6  # mm, meshing teeth must be close
RUNNING_CLEARANCE_MIN = 0.3  # mm between moving and static parts
MASS_RANGE_KG = (0.5, 8.0)
STEEL = 7.85e-6
MAX_DIFF_LINES = 80


def _close(a, b, tol):
    return abs(a - b) <= tol


def _load_shapes(model_path: Path, overrides=None):
    """Execute the model in this process to get placed kernel shapes."""
    from types import ModuleType

    from cad.dsl import Params

    src = model_path.read_text(encoding="utf-8")
    mod = ModuleType("_lathe_grade_model")
    mod.__file__ = str(model_path)
    kernel = get_kernel("occt")
    cwd = os.getcwd()
    try:
        os.chdir(model_path.parent)
        with build_context(kernel):
            exec(compile(src, str(model_path), "exec"), vars(mod))  # noqa: S102
            cls = getattr(mod, "PARAMS", Params)
            params = cls.from_overrides(overrides)
            if hasattr(mod, "build"):
                import inspect

                res = (
                    mod.build(params)
                    if inspect.signature(mod.build).parameters
                    else mod.build()
                )
            else:
                res = getattr(mod, "RESULT", None)
            if isinstance(res, Part):
                parts = {res.name or "part": res}
            elif isinstance(res, Assembly):
                parts = {n: node.placed for n, node in res.nodes.items()}
            else:
                parts = {}
            shapes = {n: p.shape_id for n, p in parts.items()}
    except Exception:
        kernel.close()
        raise
    finally:
        os.chdir(cwd)
    return kernel, shapes


def _side_faces(faces):
    return [f for f in faces if f.normal_or_axis and abs(f.normal_or_axis[2]) < 0.5]


def _teeth(body, faces):
    """Return (external_teeth, internal_teeth, r_outer_tips, r_inner_tips)."""
    cx, cy = body.center_of_mass[0], body.center_of_mass[1]
    side = _side_faces(faces)
    if not side:
        return 0, 0, None, None
    rs = [(hypot(f.centroid[0] - cx, f.centroid[1] - cy), f) for f in side]
    rmax = max(r for r, _ in rs)
    rmin = min(r for r, _ in rs)
    outer = sum(1 for r, _ in rs if r > rmax - 0.05)
    inner = sum(1 for r, _ in rs if r < rmin + 0.05)
    return outer, inner, rmax, rmin


def _xy_center(body):
    return body.center_of_mass[0], body.center_of_mass[1]


def _bbox(body):
    return tuple(body.bbox.min_pt) + tuple(body.bbox.max_pt)


def _changed_lines(before, after):
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), n=0)
    return sum(line.startswith(("+", "-")) for line in list(diff)[2:])


def _distance(kernel, shapes, a, b):
    value = kernel.min_distance(shapes[a], shapes[b]).distance
    if not isfinite(value) or value < 0:
        raise ValueError(f"Invalid distance {a}|{b}: {value}")
    return value


def _axis_gap(kernel, shape, x, y, lo, hi):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    axis = BRepBuilderAPI_MakeEdge(gp_Pnt(x, y, lo), gp_Pnt(x, y, hi)).Edge()
    query = BRepExtrema_DistShapeShape(kernel._shapes[shape], axis)
    if not query.IsDone() or not isfinite(query.Value()):
        raise ValueError(f"Axis distance failed at {(x, y)}")
    return query.Value()


def _pins(bodies, planet, gear_z0, gear_z1):
    x, y = _xy_center(bodies[planet])
    return [
        n for n, b in bodies.items() if n != planet
        and hypot(b.center_of_mass[0]-x, b.center_of_mass[1]-y) < 0.5
        and b.bbox.max_pt[0]-b.bbox.min_pt[0] <= 12
        and b.bbox.min_pt[2] <= gear_z0 + 0.5 and b.bbox.max_pt[2] >= gear_z1 - 0.5
        and b.hole_summary
    ]


def _is_carrier_candidate(
    name, body, *, planets, bodies, gear_z0, gear_z1, output_shafts, ring, housing, kernel, shapes
) -> bool:
    """Check pin and shaft engagement independently of static contact."""
    if name in housing or name == ring or name not in shapes or len(planets) != N_PLANETS:
        return False
    x0, y0, _, x1, y1, top = _bbox(body)
    axis = _xy_center(bodies[ring]) if ring else (0, 0)
    cx, cy = _xy_center(body)
    if top < gear_z1 - 0.5 or hypot(cx - axis[0], cy - axis[1]) >= 3:
        return False
    centers = [_xy_center(bodies[p]) for p in planets]
    if not all(x0 - 0.5 <= x <= x1 + 0.5 and y0 - 0.5 <= y <= y1 + 0.5 for x, y in centers):
        return False
    if not any(
        _distance(kernel, shapes, name, shaft) <= 2.5
        for shaft in output_shafts
    ):
        return False

    for planet, (x, y) in zip(planets, centers):
        if any(
            h.get("axis") and abs(h["axis"][2]) > 0.99
            and hypot(h["centroid"][0]-x, h["centroid"][1]-y) <= 2
            for h in body.hole_summary
        ):
            continue
        pins = _pins(bodies, planet, gear_z0, gear_z1)
        if pins:
            if not any(_distance(kernel, shapes, name, pin) <= 0.3 for pin in pins):
                return False
        elif _axis_gap(kernel, shapes[name], x, y, gear_z0, gear_z1) > 6:
            return False
    return True


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    model_path = Path(model_path)
    expected_ratio = int(os.environ.get("LATHE_EXPECTED_RATIO", "4"))
    spec = SPECS[expected_ratio]
    gates: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {"expected_ratio": expected_ratio}

    def gate(name, passed, actual, expected):
        gates.append(
            {
                "name": name,
                "passed": bool(passed),
                "detail": "" if passed else f"Expected {expected}, got {actual}",
                "actual": actual,
                "expected": expected,
            }
        )

    def result():
        return {
            "passed": all(g["passed"] for g in gates),
            "gates": gates,
            "metrics": metrics,
        }

    bodies = {b.name: b for b in report.bodies}
    valid = (
        report.ok
        and bool(report.bodies)
        and len(bodies) == len(report.bodies)
        and all(b.valid and b.is_closed_manifold and b.solid_count == 1 for b in report.bodies)
    )
    gate(
        "valid_solids",
        valid,
        {
            "ok": report.ok,
            "bodies": len(report.bodies),
            "invalid": [b.name for b in report.bodies if not (b.valid and b.is_closed_manifold and b.solid_count == 1)],
            "errors": [e.message for e in report.errors][:5],
        },
        "build ok and every body a valid closed single solid",
    )
    if not report.ok or not report.bodies:
        return result()

    try:
        pick = PickMap.model_validate_json(Path(report.artifacts["pick_map"]).read_text())
        faces = {b.name: b.faces for b in pick.bodies}
    except Exception as exc:  # noqa: BLE001
        gate("verification", False, f"pick map unreadable: {exc}", "pick map")
        return result()

    # ---- identify gears -------------------------------------------------
    info = {}
    for name, b in bodies.items():
        ext, inte, rmax, rmin = _teeth(b, faces.get(name, []))
        info[name] = {"ext": ext, "int": inte, "rmax": rmax, "rmin": rmin}

    # ring: internal teeth, largest internal tooth count >= 30
    rings = [n for n, i in info.items() if i["int"] >= 30 and i["rmin"] and i["rmin"] > 20]
    ring = max(rings, key=lambda n: bodies[n].volume) if rings else None
    axis = _xy_center(bodies[ring]) if ring else (0.0, 0.0)

    def dist_axis(n):
        cx, cy = _xy_center(bodies[n])
        return hypot(cx - axis[0], cy - axis[1])

    externals = [
        n
        for n, i in info.items()
        if n != ring and 8 <= i["ext"] <= 40 and i["rmax"] and i["rmax"] < 40
        and (bodies[n].bbox.max_pt[2] - bodies[n].bbox.min_pt[2]) > 3
    ]
    suns = [n for n in externals if dist_axis(n) < 2.0]
    sun = max(suns, key=lambda n: bodies[n].volume) if suns else None
    planets = [n for n in externals if n != sun and dist_axis(n) > 5.0]

    metrics["identified"] = {"ring": ring, "sun": sun, "planets": planets}
    z_sun = info[sun]["ext"] if sun else None
    z_planets = [info[p]["ext"] for p in planets]
    z_ring = info[ring]["int"] if ring else None
    metrics["tooth_counts"] = {"sun": z_sun, "planets": z_planets, "ring": z_ring}

    gate(
        "gear_train_present",
        ring is not None and sun is not None and len(planets) == N_PLANETS,
        metrics["identified"],
        "one sun, three planets and one internal ring gear",
    )

    counts_ok = (
        z_sun == spec["sun"]
        and len(z_planets) == N_PLANETS
        and all(z == spec["planet"] for z in z_planets)
        and z_ring == spec["ring"]
    )
    ratio = None
    if z_sun and z_ring:
        ratio = 1 + z_ring / z_sun
    metrics["ratio"] = ratio
    gate(
        "tooth_counts_and_ratio",
        counts_ok and ratio is not None and _close(ratio, expected_ratio, 1e-6),
        metrics["tooth_counts"] | {"ratio": ratio},
        {"sun": spec["sun"], "planet": spec["planet"], "ring": spec["ring"], "ratio": expected_ratio},
    )

    assembly_ok = (
        z_sun is not None
        and z_ring is not None
        and len(z_planets) == N_PLANETS
        and all(z_sun + 2 * zp == z_ring for zp in z_planets)
        and (z_sun + z_ring) % N_PLANETS == 0
    )
    gate(
        "assembly_condition",
        assembly_ok,
        metrics["tooth_counts"],
        "sun + 2*planet = ring and (sun + ring) divisible by 3",
    )

    module_ok = False
    module_est = None
    if sun and info[sun]["rmax"] and z_sun:
        module_est = info[sun]["rmax"] / (z_sun / 2 + 1)
        module_ok = _close(module_est, MODULE, 0.06)
    metrics["module_estimate"] = module_est
    gate("module", module_ok, module_est, f"{MODULE} mm (from sun tip radius)")

    # ---- center distances and planet spacing -----------------------------
    cd_expected = MODULE * (spec["sun"] + spec["planet"]) / 2
    cds = [dist_axis(p) for p in planets]
    cd_ok = len(cds) == N_PLANETS and all(_close(c, cd_expected, 0.25) for c in cds)
    angles = sorted(
        degrees(atan2(_xy_center(bodies[p])[1] - axis[1], _xy_center(bodies[p])[0] - axis[0])) % 360
        for p in planets
    )
    spacing_ok = False
    if len(angles) == N_PLANETS:
        gaps = [(angles[(i + 1) % N_PLANETS] - angles[i]) % 360 for i in range(N_PLANETS)]
        spacing_ok = all(_close(g, 120.0, 1.0) for g in gaps)
    metrics["center_distances"] = [round(c, 3) for c in cds]
    metrics["planet_angles"] = [round(a, 2) for a in angles]
    gate(
        "center_distances",
        cd_ok and spacing_ok,
        {"center_distances": metrics["center_distances"], "expected": cd_expected, "angles": metrics["planet_angles"]},
        f"planets at {cd_expected} mm from the sun axis, 120 degrees apart",
    )

    # ---- shafts, carrier, bearings ---------------------------------------
    def cyl_radii(n):
        return [h["radius"] for h in bodies[n].hole_summary if h.get("axis") and abs(h["axis"][2]) > 0.9]

    def on_axis(n, tol=1.0):
        return dist_axis(n) < tol

    gear_z0 = min(bodies[n].bbox.min_pt[2] for n in ([sun] if sun else []) + planets + ([ring] if ring else [])) if (sun or planets or ring) else 0
    gear_z1 = max(bodies[n].bbox.max_pt[2] for n in ([sun] if sun else []) + planets + ([ring] if ring else [])) if (sun or planets or ring) else 0
    gear_names = set(([sun] if sun else []) + planets + ([ring] if ring else []))

    input_shafts = [
        n for n, b in bodies.items()
        if n not in gear_names and on_axis(n)
        and any(_close(r, INPUT_SHAFT_R, 0.15) for r in cyl_radii(n))
        and b.bbox.min_pt[2] < gear_z0 - 1.0
        and (b.bbox.max_pt[0] - b.bbox.min_pt[0]) < 2 * INPUT_SHAFT_R + 6
    ]
    output_shafts = [
        n for n, b in bodies.items()
        if n not in gear_names and on_axis(n)
        and any(_close(r, OUTPUT_SHAFT_R, 0.15) for r in cyl_radii(n))
        and b.bbox.max_pt[2] > gear_z1 + 1.0
        and (b.bbox.max_pt[0] - b.bbox.min_pt[0]) < 2 * OUTPUT_SHAFT_R + 8
    ]
    metrics["input_shaft_candidates"] = input_shafts
    metrics["output_shaft_candidates"] = output_shafts
    gate(
        "shafts",
        bool(input_shafts) and bool(output_shafts),
        {"input": input_shafts, "output": output_shafts},
        "input shaft dia 10 below the gears and output shaft dia 12 above, both on axis",
    )

    def housing_evidence(n):
        radii = cyl_radii(n)
        bolts = sum(_close(r, BOLT_HOLE_R, 0.3) for r in radii)
        seat = any(_close(r, 13, .5) or _close(r, 14, .5) for r in radii)
        return bolts >= BOLT_COUNT, seat, bodies[n].volume

    outer = [n for n, b in bodies.items() if n not in gear_names and on_axis(n, 3)
             and b.bbox.max_pt[0]-b.bbox.min_pt[0] > 2*(spec["bolt_circle_r"]-12)]
    housing = sorted(outer, key=housing_evidence, reverse=True)[:2]
    metrics["housing_candidates"] = housing

    kernel = None
    try:
        kernel, shapes = _load_shapes(model_path)
        if set(shapes) != set(bodies):
            raise ValueError(f"Placed shape mismatch {sorted(set(bodies)^set(shapes))}")
        carriers = [
            n for n, b in bodies.items()
            if n not in gear_names and n not in input_shafts and n not in output_shafts
            and _is_carrier_candidate(
                n, b, planets=planets, bodies=bodies, gear_z0=gear_z0, gear_z1=gear_z1,
                output_shafts=output_shafts, ring=ring, housing=housing, kernel=kernel, shapes=shapes,
            )
        ]
    except Exception as exc:  # noqa: BLE001
        if kernel is not None:
            kernel.close()
        gate("verification", False, str(exc), "complete shapes and carrier distances")
        return result()
    metrics["carrier_candidates"] = carriers
    gate("carrier", bool(carriers), carriers, "a carrier spanning the three planet centers")

    # bearings or bearing seats: annular bodies or housing bores around each shaft
    def bearing_like(shaft_r, seat_r):
        found = []
        for n in bodies:
            if n in gear_names or not on_axis(n, 1.5):
                continue
            rs = cyl_radii(n)
            if any(_close(r, shaft_r, 0.3) for r in rs) and any(r >= seat_r - 0.5 for r in rs):
                found.append(n)
        return found

    in_bear = bearing_like(INPUT_SHAFT_R, 13.0)
    out_bear = bearing_like(OUTPUT_SHAFT_R, 14.0)
    metrics["bearing_candidates"] = {"input": in_bear, "output": out_bear}
    gate(
        "bearings_or_seats",
        bool(in_bear) and bool(out_bear),
        metrics["bearing_candidates"],
        "bearing or bearing seat around the input shaft (OD 26) and output shaft (OD 28)",
    )

    two_piece = len(housing) == 2 and all(
        (bodies[h].bbox.max_pt[0] - bodies[h].bbox.min_pt[0]) > 2 * (spec["bolt_circle_r"] - 12) for h in housing
    )
    gate("two_piece_housing", two_piece, {h: round(bodies[h].volume) for h in housing}, "two housing pieces")

    enclosed = False
    if housing and (sun or planets or ring):
        train = ([sun] if sun else []) + planets + ([ring] if ring else [])
        hx0 = min(bodies[h].bbox.min_pt[0] for h in housing)
        hy0 = min(bodies[h].bbox.min_pt[1] for h in housing)
        hz0 = min(bodies[h].bbox.min_pt[2] for h in housing)
        hx1 = max(bodies[h].bbox.max_pt[0] for h in housing)
        hy1 = max(bodies[h].bbox.max_pt[1] for h in housing)
        hz1 = max(bodies[h].bbox.max_pt[2] for h in housing)
        enclosed = all(
            bodies[t].bbox.min_pt[0] >= hx0 - 0.01
            and bodies[t].bbox.min_pt[1] >= hy0 - 0.01
            and bodies[t].bbox.max_pt[0] <= hx1 + 0.01
            and bodies[t].bbox.max_pt[1] <= hy1 + 0.01
            and bodies[t].bbox.min_pt[2] >= hz0 - 0.01
            and bodies[t].bbox.max_pt[2] <= hz1 + 0.01
            for t in train
        )
        metrics["housing_bbox"] = [round(v, 2) for v in (hx0, hy0, hz0, hx1, hy1, hz1)]
    gate("housing_encloses_gear_train", enclosed, metrics.get("housing_bbox"), "housing bounds contain sun, planets and ring")

    # ---- bolt pattern ------------------------------------------------------
    holes = []
    for h in housing:
        for f in bodies[h].hole_summary:
            if _close(f["radius"], BOLT_HOLE_R, 0.3) and f.get("axis") and abs(f["axis"][2]) > 0.9:
                holes.append((f["centroid"][0], f["centroid"][1]))
    uniq = []
    for x, y in holes:
        if not any(hypot(x - u, y - v) < 0.5 for u, v in uniq):
            uniq.append((x, y))
    bolt_r = [hypot(x - axis[0], y - axis[1]) for x, y in uniq]
    bolt_angles = sorted(degrees(atan2(y - axis[1], x - axis[0])) % 360 for x, y in uniq)
    bolt_ok = (
        len(uniq) == BOLT_COUNT
        and all(_close(r, spec["bolt_circle_r"], 0.6) for r in bolt_r)
    )
    if bolt_ok:
        gaps = [(bolt_angles[(i + 1) % BOLT_COUNT] - bolt_angles[i]) % 360 for i in range(BOLT_COUNT)]
        bolt_ok = all(_close(g, 60.0, 1.5) for g in gaps)
    metrics["bolt_holes"] = {"count": len(uniq), "radii": [round(r, 2) for r in bolt_r], "angles": [round(a, 1) for a in bolt_angles]}
    gate(
        "bolt_pattern",
        bolt_ok,
        metrics["bolt_holes"],
        f"{BOLT_COUNT} bolt holes dia 4.5 on a {2 * spec['bolt_circle_r']:.2f} mm bolt circle, 60 degrees apart",
    )

    # flange diameter
    flange_d = None
    if housing:
        flange_d = max(bodies[h].bbox.max_pt[0] - bodies[h].bbox.min_pt[0] for h in housing)
    metrics["flange_diameter"] = flange_d
    gate(
        "housing_size",
        flange_d is not None and _close(flange_d, spec["flange_d"], 3.0),
        flange_d,
        f"flange outer diameter {spec['flange_d']} +/- 3 mm",
    )

    # ---- interference ------------------------------------------------------
    overlaps = [i for i in report.interferences if i.overlap_volume > OVERLAP_TOL]
    metrics["interference_pairs"] = [
        {"a": i.part_a, "b": i.part_b, "overlap_mm3": round(i.overlap_volume, 3)} for i in report.interferences
    ]
    metrics["interference_volume_mm3"] = round(sum(i.overlap_volume for i in report.interferences), 3)
    gate(
        "no_interference",
        not overlaps,
        metrics["interference_pairs"],
        f"no pair overlapping by more than {OVERLAP_TOL} mm^3",
    )

    # ---- distances: meshing and running clearance --------------------------
    def dist(a, b):
        return _distance(kernel, shapes, a, b)

    try:
        mesh_ok = False
        mesh_detail = {}
        if kernel and sun in shapes and ring in shapes and planets and all(p in shapes for p in planets):
            sp = {p: dist(sun, p) for p in planets}
            pr = {p: dist(p, ring) for p in planets}
            mesh_detail = {"sun_planet": {k: round(v, 3) for k, v in sp.items()}, "planet_ring": {k: round(v, 3) for k, v in pr.items()}}
            mesh_ok = all(v <= MESH_GAP_MAX for v in sp.values()) and all(v <= MESH_GAP_MAX for v in pr.values())
        metrics["mesh_gaps"] = mesh_detail
        gate("meshing_contact", mesh_ok, mesh_detail, f"each planet within {MESH_GAP_MAX} mm of the sun and the ring")

        moving = set(([sun] if sun else []) + planets + input_shafts + output_shafts)
        # planets ride on pins that move with the carrier; include carrier bodies
        moving |= set(carriers)
        static = set(([ring] if ring else []) + housing)
        for planet in planets:
            moving.update(_pins(bodies, planet, gear_z0, gear_z1))
        clamps = []
        for n in sorted(set(bodies)-static-moving):
            b = bodies[n]
            if (on_axis(n, 3) and b.bbox.max_pt[0]-axis[0] > cd_expected
                    and _axis_gap(kernel, shapes[n], *axis, b.bbox.min_pt[2], b.bbox.max_pt[2]) > cd_expected
                    and any(dist(n, h) <= 1e-5 for h in static)):
                clamps.append(n)
        static.update(clamps)
        metrics["stationary_clamps"] = clamps
        clear_detail = {}
        clear_ok = False
        min_clear = None
        if kernel and moving and static:
            clear_ok = True
            for mname, sname in itertools.product(sorted(moving), sorted(static)):
                # planets mesh with the ring; that gap is checked by meshing_contact
                if sname == ring and mname in planets:
                    continue
                d = dist(mname, sname)
                clear_detail[f"{mname}|{sname}"] = round(d, 3)
                min_clear = d if min_clear is None else min(min_clear, d)
                if d < RUNNING_CLEARANCE_MIN:
                    clear_ok = False
        metrics["running_clearances"] = clear_detail
        metrics["min_running_clearance"] = min_clear
        gate(
            "running_clearance",
            clear_ok,
            {k: v for k, v in clear_detail.items() if v < RUNNING_CLEARANCE_MIN} or min_clear,
            f"moving parts at least {RUNNING_CLEARANCE_MIN} mm from ring and housing",
        )

    except Exception as exc:  # noqa: BLE001
        gate("verification", False, str(exc), "all mesh and running distances")
        return result()
    finally:
        kernel.close()

    # ---- mass ----------------------------------------------------------------
    volume = sum(b.volume for b in report.bodies)
    mass = volume * STEEL
    metrics["total_volume_mm3"] = round(volume, 1)
    metrics["mass_kg_steel"] = round(mass, 3)
    gate("reasonable_mass", MASS_RANGE_KG[0] <= mass <= MASS_RANGE_KG[1], round(mass, 3), f"{MASS_RANGE_KG} kg at steel density")

    # ---- revision locality -----------------------------------------------------
    if starter_model_path is not None and Path(starter_model_path).is_file():
        lines = _changed_lines(Path(starter_model_path).read_text(), model_path.read_text())
        metrics["diff_lines"] = lines
        gate("revision_locality", 0 < lines < MAX_DIFF_LINES, lines, f"0 < changed lines < {MAX_DIFF_LINES}")

    return result()
