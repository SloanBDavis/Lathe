"""Golden reference: single-stage planetary reducer, 4:1 nominal, 5:1 by params."""

from math import cos, radians, sin, tau

from cad.dsl import Assembly, Param, Params, Part, Sketch, Z

N_PLANETS = 3
GEAR_Z0 = 16.0  # bottom of the gear plane
WALL = 5.0
RIM = 4.0
FLANGE_EXT = 12.0
FLANGE_T = 6.0
BASE_T = 8.0
CARRIER_GAP = 2.0
CARRIER_T = 6.0
COVER_GAP = 2.0
COVER_T = 8.0
BOLT_COUNT = 6
BOLT_HOLE_R = 2.25


class PARAMS(Params):
    module = Param(1.5, 1.5, 1.5)
    sun_teeth = Param(18, 18, 18, unit="teeth")
    planet_teeth = Param(18, 18, 27, unit="teeth")
    ring_teeth = Param(54, 54, 72, unit="teeth")
    face_width = Param(12.0, 12.0, 12.0)
    input_shaft_dia = Param(10.0, 10.0, 10.0)
    output_shaft_dia = Param(12.0, 12.0, 12.0)
    planet_pin_dia = Param(6.0, 6.0, 6.0)


def ext_profile(teeth, module):
    pitch = teeth * module / 2
    pts = []
    for i in range(teeth):
        for off, h in [(-0.33, -1.25), (-0.105, 1), (0.105, 1), (0.33, -1.25)]:
            a = tau * (i + off) / teeth
            r = pitch + h * module
            pts.append((r * cos(a), r * sin(a)))
    return pts


def int_profile(teeth, module):
    pitch = teeth * module / 2
    pts = []
    for i in range(teeth):
        for off, h in [(-0.33, 1.25), (-0.105, -1), (0.105, -1), (0.33, 1.25)]:
            a = tau * (i + off) / teeth
            r = pitch + h * module
            pts.append((r * cos(a), r * sin(a)))
    return pts


def tube(r_out, r_in, z0, z1):
    part = Part.cylinder(r_out, z1 - z0).translate(0, 0, z0)
    if r_in > 0:
        part = part.cut(Part.cylinder(r_in, z1 - z0 + 2).translate(0, 0, z0 - 1))
    return part


def build(params: PARAMS) -> Assembly:
    a = Assembly()
    m = params.module
    fw = params.face_width
    zs, zp, zr = params.sun_teeth, params.planet_teeth, params.ring_teeth
    cd = m * (zs + zp) / 2
    r_in_shaft = params.input_shaft_dia / 2
    r_out_shaft = params.output_shaft_dia / 2
    r_pin = params.planet_pin_dia / 2

    ring_outer_r = zr * m / 2 + 1.25 * m + RIM
    body_r = ring_outer_r + WALL
    flange_r = body_r + FLANGE_EXT
    bolt_r = body_r + FLANGE_EXT / 2
    shoulder_r = ring_outer_r - 3.0

    g0, g1 = GEAR_Z0, GEAR_Z0 + fw
    carrier_z0 = g1 + CARRIER_GAP
    carrier_z1 = carrier_z0 + CARRIER_T
    flange_z0 = carrier_z1 + COVER_GAP
    split_z = flange_z0 + FLANGE_T
    top_z = split_z + COVER_T
    carrier_r = cd + r_pin + 4.0
    planets = [
        (cd * cos(radians(120 * i)), cd * sin(radians(120 * i))) for i in range(N_PLANETS)
    ]
    bolts = [
        (bolt_r * cos(radians(60 * k + 30)), bolt_r * sin(radians(60 * k + 30)))
        for k in range(BOLT_COUNT)
    ]

    # Gear train
    sun = Sketch().polygon(ext_profile(zs, m)).circle_hole(r_in_shaft).extrude(fw)
    a.add_instance("sun", sun, (0, 0, g0))
    planet = Sketch().polygon(ext_profile(zp, m)).circle_hole(r_pin).extrude(fw)
    planet_rot = 180 - 180 / zp
    for i, (x, y) in enumerate(planets):
        a.add_instance(f"planet_{i + 1}", planet, (x, y, g0), (Z, 120 * i + planet_rot))
    ring = Part.cylinder(ring_outer_r, fw).cut(
        Sketch().polygon(int_profile(zr, m)).extrude(fw + 2).translate(0, 0, -1)
    )
    ring_phase = 0.0 if zp % 2 == 0 else 180 / zr
    a.add_instance("ring", ring, (0, 0, g0), (Z, ring_phase))

    # Shafts, pins and carrier
    a.add_instance("input_shaft", Part.cylinder(r_in_shaft, g1 + 15.0), (0, 0, -15.0))
    carrier = Part.cylinder(carrier_r, CARRIER_T).translate(0, 0, carrier_z0)
    carrier = carrier.cut(
        Part.cylinder(r_out_shaft, CARRIER_T + 2).translate(0, 0, carrier_z0 - 1)
    )
    pin_holes = [
        Part.cylinder(r_pin, CARRIER_T + 2).translate(x, y, carrier_z0 - 1)
        for x, y in planets
    ]
    a.add("carrier", carrier.cut(*pin_holes))
    a.add_instance(
        "output_shaft", Part.cylinder(r_out_shaft, top_z + 12.0 - carrier_z0), (0, 0, carrier_z0)
    )
    for i, (x, y) in enumerate(planets):
        pin = Part.cylinder(r_pin, carrier_z1 - (g0 - 2.0)).translate(x, y, g0 - 2.0)
        a.add(f"planet_pin_{i + 1}", pin)

    # Bearings: 6000 (10x26x8) on the input, 6001 (12x28x8) on the output
    a.add("input_bearing", tube(13.0, r_in_shaft, 0.0, BASE_T))
    a.add("output_bearing", tube(14.0, r_out_shaft, split_z, top_z))

    # Two-piece housing
    base = Part.cylinder(body_r, flange_z0)
    base = base.union(Part.cylinder(flange_r, FLANGE_T).translate(0, 0, flange_z0))
    base = base.cut(Part.cylinder(shoulder_r, flange_z0 + FLANGE_T - BASE_T + 1).translate(0, 0, BASE_T))
    base = base.cut(Part.cylinder(ring_outer_r, flange_z0 - g0 + 1).translate(0, 0, g0))
    base = base.cut(Part.cylinder(13.0, BASE_T + 2).translate(0, 0, -1))
    base = base.cut(
        *(Part.cylinder(BOLT_HOLE_R, FLANGE_T + 2).translate(x, y, flange_z0 - 1) for x, y in bolts)
    )
    a.add("housing_base", base)

    cover = Part.cylinder(flange_r, FLANGE_T).translate(0, 0, split_z)
    cover = cover.union(Part.cylinder(body_r, COVER_T).translate(0, 0, split_z))
    cover = cover.cut(
        Part.cylinder(shoulder_r, COVER_T - 3.0 + 1.0).translate(0, 0, split_z - 1)
    )
    cover = cover.cut(Part.cylinder(14.0, COVER_T + 2).translate(0, 0, split_z - 1))
    cover = cover.cut(
        *(Part.cylinder(BOLT_HOLE_R, FLANGE_T + 2).translate(x, y, split_z - 1) for x, y in bolts)
    )
    a.add("housing_cover", cover)
    return a
