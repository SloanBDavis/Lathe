"""Single-stage planetary reducer. Gear faces run from Z=0 to Z=face_width."""

from math import acos, cos, pi, radians, sin, tan, tau

from cad.dsl import Assembly, Param, Params, Part, Plane, Sketch, expect_clearance


class PARAMS(Params):
    module = Param(1.5)
    sun_teeth = Param(18, unit="")
    planet_teeth = Param(27, unit="")
    ring_teeth = Param(72, unit="")
    planet_count = Param(3, unit="")
    pressure_angle = Param(20.0, unit="deg")
    backlash = Param(0.18, description="Combined pitch-circle backlash")
    face_width = Param(12.0, min=10, max=16)
    ring_od = Param(119.75)
    housing_wall = Param(5.0)
    flange_od = Param(153.75)
    flange_thickness = Param(5.0)
    bolt_circle_diameter = Param(141.75)
    bolt_count = Param(6, unit="")
    bolt_hole_diameter = Param(4.5)
    bolt_diameter = Param(4.0)
    head_diameter = Param(7.0)
    head_height = Param(4.0)
    socket_af = Param(3.0)
    nut_af = Param(7.0)
    nut_height = Param(3.2)
    input_shaft_diameter = Param(10.0)
    output_shaft_diameter = Param(12.0)
    input_extension = Param(20.0)
    output_extension = Param(24.0)
    flat_depth = Param(1.0)
    input_bearing_od = Param(26.0)
    output_bearing_od = Param(28.0)
    input_bearing_width = Param(8.0)
    output_bearing_width = Param(8.0)
    bearing_shoulder = Param(2.0)
    pin_diameter = Param(6.0)
    journal_clearance = Param(0.05, description="Radial pin clearance")
    carrier_thickness = Param(6.0)
    carrier_od = Param(82.5)
    window_diameter = Param(16.0)
    axial_gap = Param(0.8)
    shaft_clearance = Param(1.0)
    minimum_clearance = Param(0.3)
    spacer_thickness = Param(0.6)
    ring_land = Param(2.5, description="Radial width of ring clamping shoulders")
    edge_break = Param(0.5)


def polar(r, a):
    return r * cos(a), r * sin(a)


def turn(points):
    return Sketch(Plane.xz()).polygon(points).revolve((0, 0, 0), (0, 0, 1))


def hexagon(af):
    return [polar(af / (2 * cos(pi / 6)), i * pi / 3) for i in range(6)]


def teeth(p, count, internal=False):
    # For the ring, trace the void. Its lobes are widened tooth spaces.
    pitch = p.module * count / 2
    alpha = radians(p.pressure_angle)
    base = pitch * cos(alpha)
    root = pitch - p.module * (1 if internal else 1.25)
    tip = pitch + p.module * (1.25 if internal else 1)
    half = pi / (2 * count) + (1 if internal else -1) * p.backlash / (4 * pitch)
    # Internal tooth spaces use straight flanks tangent to the pitch
    # involute. External teeth interpolate the involute at the pitch
    # circle, continuing radially below the base circle.
    if internal:
        flank = [
            (rad, half - tan(alpha) * (rad - pitch) / pitch) for rad in (root, tip)
        ]
    else:
        flank = []
        for rad in (root, base, pitch, tip):
            angle = acos(min(1, base / rad))
            flank.append((rad, half + tan(alpha) - alpha - (tan(angle) - angle)))
    points = []
    for k in range(count):
        # Odd planets present a tooth outward when a gap faces the sun.
        mid = tau * (k + (0.5 if internal and p.planet_teeth % 2 == 0 else 0)) / count
        points.extend(polar(rad, mid - w) for rad, w in flank)
        points.extend(polar(rad, mid + w) for rad, w in reversed(flank))
    return Sketch().polygon(points)


def housing(p, upper, floor, shaft, seat, width, bolts):
    # Local axial coordinate increases outwards from the cavity floor.
    sign = 1 if upper else -1
    split = sign * (p.face_width + p.spacer_thickness - floor)
    f = p.flange_od / 2
    r = p.ring_od / 2
    wall = p.housing_wall
    body = r + wall
    land = r - p.ring_land
    c = p.edge_break
    lip = split + p.flange_thickness
    end = width + p.bearing_shoulder
    boss = seat + wall
    profile = [(shaft + p.shaft_clearance, 0), (land, 0)]
    if not upper:
        profile += [(land, floor), (r, floor), (r, split)]
    else:
        profile += [(land, split)]
    profile += [
        (f - c, split),
        (f, split + c),
        (f, lip - c),
        (f - c, lip),
        (body + 1, lip),
        (body, lip + 1),
        (body, wall - 1),
        (body - 2, wall + 1),
        (body - 5, wall + 1),
        (body - 6, wall),
        (boss + 3, wall),
        (boss, wall + 3),
        (boss, end - c),
        (boss - c, end),
        (seat + c, end),
        (seat, end - c),
        (seat, p.bearing_shoulder),
        (shaft + p.shaft_clearance, p.bearing_shoulder),
    ]
    shell = turn([(x, floor + sign * z) for x, z in profile])
    drill = Part.cylinder(p.bolt_hole_diameter / 2, p.flange_thickness + 2)
    return shell.cut(
        *(
            drill.translate(
                x,
                y,
                p.face_width
                + p.spacer_thickness
                - 1
                - (0 if upper else p.flange_thickness),
            )
            for x, y in bolts
        )
    )


def bearing(inner, outer, z, width):
    # One solid per bearing, with recessed shields between race lands.
    a, b = inner + 2, outer - 2
    t = z + width
    return turn(
        [
            (inner, z + 0.3),
            (inner + 0.3, z),
            (a, z),
            (a, z + 0.45),
            (b, z + 0.45),
            (b, z),
            (outer - 0.3, z),
            (outer, z + 0.3),
            (outer, t - 0.3),
            (outer - 0.3, t),
            (b, t),
            (b, t - 0.45),
            (a, t - 0.45),
            (a, t),
            (inner + 0.3, t),
            (inner, t - 0.3),
        ]
    )


def shaft(p, radius, start, end, extension, upper):
    c = p.edge_break
    rod = turn(
        [
            (0, start),
            (radius - c, start),
            (radius, start + c),
            (radius, end - c),
            (radius - c, end),
            (0, end),
        ]
    )
    flat = Part.box(4 * radius, 2 * radius, extension - 2)
    return rod.cut(
        flat.translate(
            -2 * radius,
            radius - p.flat_depth,
            end - extension + 3 if upper else start - 1,
        )
    )


def fasteners(p, assembly, bolts):
    # Simplified M4 threads represented by mating nominal cylinders.
    r, h = p.bolt_diameter / 2, p.head_diameter / 2
    bottom = p.face_width + p.spacer_thickness - p.flange_thickness - p.nut_height
    shoulder = p.face_width + p.spacer_thickness + p.flange_thickness
    top = shoulder + p.head_height
    bolt = turn(
        [
            (0, bottom - 1),
            (r - 0.4, bottom - 1),
            (r, bottom - 0.6),
            (r, shoulder),
            (h, shoulder),
            (h, top - 0.4),
            (h - 0.4, top),
            (0, top),
        ]
    )
    key = Sketch(Plane.xy(top - p.head_height / 2)).polygon(hexagon(p.socket_af))
    bolt = bolt.cut(key.extrude(p.head_height))
    nut = (
        Sketch(Plane.xy(bottom))
        .polygon(hexagon(p.nut_af))
        .circle_hole(r)
        .extrude(p.nut_height)
    )
    for i, (x, y) in enumerate(bolts, 1):
        assembly.add_instance(f"bolt_{i}", bolt, (x, y, 0), color=(0.21, 0.25, 0.30))
        assembly.add_instance(f"nut_{i}", nut, (x, y, 0), color=(0.32, 0.37, 0.42))


def build(p):
    s, n, r, count = p.sun_teeth, p.planet_teeth, p.ring_teeth, p.planet_count
    if s + 2 * n != r or (s + r) % count:
        raise ValueError("Incompatible pitch diameters or equally spaced planet phases")
    distance = p.module * (s + n) / 2
    w, gap = p.face_width, p.axial_gap
    plate = w + gap
    hub = plate + p.carrier_thickness
    ri, ro = p.input_shaft_diameter / 2, p.output_shaft_diameter / 2
    pin_r = p.pin_diameter / 2
    a = Assembly("Planetary reducer")
    steel = (0.66, 0.73, 0.79)
    bronze = (0.87, 0.55, 0.19)
    a.add("sun", teeth(p, s).circle_hole(ri).extrude(w), color=bronze)
    ring = Sketch().circle(p.ring_od / 2).hole(teeth(p, r, True)).extrude(w)
    a.add("ring", ring, color=(0.33, 0.41, 0.49))
    # Clamp the ring against the base shoulder via a ground spacer.
    spacer = (
        Sketch(Plane.xy(w))
        .circle(p.ring_od / 2)
        .circle_hole(p.ring_od / 2 - p.ring_land)
    )
    a.add("ring_spacer", spacer.extrude(p.spacer_thickness), color=steel)
    planet = teeth(p, n).circle_hole(pin_r + p.journal_clearance).extrude(w)
    pin = Part.cylinder(pin_r, hub)
    disk = Sketch(Plane.xy(plate)).circle(p.carrier_od / 2).circle_hole(ro)
    for i in range(count):
        angle = tau * i / count
        xy = polar(distance, angle)
        # The inward radius meets a sun tooth at station zero. Advance
        # the planet relative to its radial frame by the sun pitch phase.
        phase = angle * (1 + s / n) + pi - pi / n
        a.add_instance(
            f"planet_{i + 1}", planet, (*xy, 0), ((0, 0, 1), phase * 180 / pi), steel
        )
        a.add_instance(f"pin_{i + 1}", pin, (*xy, 0), color=bronze)
        disk.circle_hole(pin_r, xy)
        disk.circle_hole(
            p.window_diameter / 2, polar(0.8 * distance, angle + pi / count)
        )
    a.add("carrier", disk.extrude(p.carrier_thickness), color=(0.20, 0.49, 0.54))

    bolts = [
        polar(p.bolt_circle_diameter / 2, tau * (i + 0.25) / p.bolt_count)
        for i in range(p.bolt_count)
    ]
    for upper, name, side, floor, inner, seat, width, extension, color in [
        (
            False,
            "base",
            "input",
            -gap,
            ri,
            p.input_bearing_od / 2,
            p.input_bearing_width,
            p.input_extension,
            (0.14, 0.27, 0.37),
        ),
        (
            True,
            "cover",
            "output",
            hub + gap,
            ro,
            p.output_bearing_od / 2,
            p.output_bearing_width,
            p.output_extension,
            (0.23, 0.43, 0.55),
        ),
    ]:
        a.add(name, housing(p, upper, floor, inner, seat, width, bolts), color=color)
        z = floor + p.bearing_shoulder if upper else floor - p.bearing_shoulder - width
        a.add(
            side + "_bearing", bearing(inner, seat, z, width), color=(0.46, 0.52, 0.58)
        )
        low, high = (plate, z + width + extension) if upper else (z - extension, w)
        a.add(
            side + "_shaft", shaft(p, inner, low, high, extension, upper), color=steel
        )
        expect_clearance(side + "_shaft", name, p.minimum_clearance)
        if upper:
            expect_clearance("carrier", name, p.minimum_clearance)
        else:
            expect_clearance("planet_1", name, p.minimum_clearance)
    expect_clearance("carrier", "ring", p.minimum_clearance)
    fasteners(p, a, bolts)
    return a
