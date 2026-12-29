"""5:1 Single-Stage Planetary Gearbox in Lathe CAD DSL.

Coordinate system:
- Gear axis along +Z (Z up), sun axis on the Z axis.
- Z = 0 is the midplane of the gear mesh.
- Input shaft enters from the bottom (-Z); output shaft exits at the top (+Z).
"""

from __future__ import annotations

import math

from cad.dsl import (
    Assembly,
    Param,
    Params,
    Part,
    Plane,
    Sketch,
    Z,
    expect_bbox,
    expect_clearance,
    expect_custom,
    expect_no_interference,
    feature,
)


class PARAMS(Params):
    # Gear train
    module = Param(1.5, min=1.35, max=1.65, step=0.05, unit="mm", description="Gear module")
    sun_teeth = Param(18, unit="count", description="Sun gear tooth count")
    planet_teeth = Param(27, unit="count", description="Planet gear tooth count")
    ring_teeth = Param(72, unit="count", description="Internal ring gear tooth count")
    planet_count = Param(3, unit="count", description="Number of planet gears")
    pressure_angle_deg = Param(20.0, unit="deg", description="Gear pressure angle")
    face_width = Param(12.0, min=8.0, max=20.0, step=1.0, unit="mm", description="Gear face width")
    backlash = Param(0.24, min=0.18, max=0.36, step=0.02, unit="mm", description="Circular backlash per gear mesh")

    # Shafts and pins
    input_shaft_d = Param(10.0, unit="mm", description="Input shaft diameter")
    output_shaft_d = Param(12.0, unit="mm", description="Output shaft diameter")
    planet_pin_d = Param(6.0, min=5.0, max=8.0, step=0.5, unit="mm", description="Planet pin diameter")
    input_shaft_ext = Param(20.0, min=12.0, max=35.0, step=1.0, unit="mm", description="Input shaft protrusion below housing")
    output_shaft_ext = Param(24.0, min=15.0, max=40.0, step=1.0, unit="mm", description="Output shaft protrusion above housing")

    # Bearings: 6000 (10 x 26 x 8) input, 6001 (12 x 28 x 8) output
    input_bearing_od = Param(26.0, unit="mm", description="Input bearing (6000) outer diameter")
    input_bearing_w = Param(8.0, unit="mm", description="Input bearing (6000) width")
    output_bearing_od = Param(28.0, unit="mm", description="Output bearing (6001) outer diameter")
    output_bearing_w = Param(8.0, unit="mm", description="Output bearing (6001) width")

    # Ring, carrier, and two-piece housing
    ring_rim_thickness = Param(
        4.0, min=3.0, max=6.0, step=0.5, unit="mm",
        description="Ring gear radial rim thickness outside root circle (gives 119.75 mm OD at default)",
    )
    housing_wall = Param(
        5.0, min=4.0, max=8.0, step=0.5, unit="mm",
        description="Housing radial and end wall thickness (gives 129.75 mm body OD at default)",
    )
    flange_width = Param(
        12.0, min=10.0, max=16.0, step=1.0, unit="mm",
        description="Radial width of mating flange (gives 153.75 mm flange OD and 141.75 mm BCD at default)",
    )
    flange_thickness = Param(
        6.0, min=4.0, max=10.0, step=0.5, unit="mm",
        description="Axial thickness of each mating flange",
    )
    bolt_count = Param(6, unit="count", description="Number of flange bolts")
    bolt_hole_d = Param(
        4.5, min=4.2, max=5.5, step=0.1, unit="mm",
        description="Flange bolt clearance hole diameter",
    )
    carrier_plate_thickness = Param(
        5.5, min=4.0, max=8.0, step=0.5, unit="mm",
        description="Axial thickness of each planet carrier plate",
    )
    running_clearance = Param(
        0.5, min=0.35, max=1.0, step=0.05, unit="mm",
        description="Minimum axial running clearance between moving and static parts",
    )


def _polar(r: float, theta: float) -> tuple[float, float]:
    return (r * math.cos(theta), r * math.sin(theta))


def _involute_angle(r: float, r_base: float) -> float:
    if r <= r_base:
        return 0.0
    t = math.sqrt((r / r_base) ** 2 - 1.0)
    return t - math.atan(t)


def _external_gear_points(
    teeth: int,
    module: float,
    pressure_angle_deg: float,
    backlash: float,
) -> list[tuple[float, float]]:
    """CCW 2D trapezoidal involute-chord profile with tooth 0 centered on +X (angle = 0)."""
    alpha = math.radians(pressure_angle_deg)
    inv_alpha = math.tan(alpha) - alpha
    r_p = module * teeth / 2.0
    r_b = r_p * math.cos(alpha)
    r_a = r_p + 1.0 * module
    r_f = r_p - 1.25 * module

    # Half tooth angular thickness at pitch circle (thinned by backlash / 2)
    half_pitch = math.pi / teeth
    psi_p = half_pitch / 2.0 - backlash / (4.0 * r_p)
    psi_b = psi_p + inv_alpha
    psi_tip = psi_b - _involute_angle(r_a, r_b)

    pts: list[tuple[float, float]] = []
    pitch_angle = 2.0 * math.pi / teeth

    for i in range(teeth):
        tc = i * pitch_angle
        pts.append(_polar(r_f, tc - psi_b))
        pts.append(_polar(r_a, tc - psi_tip))
        pts.append(_polar(r_a, tc + psi_tip))
        pts.append(_polar(r_f, tc + psi_b))

    return pts


def _internal_gear_points(
    teeth: int,
    module: float,
    pressure_angle_deg: float,
    backlash: float,
) -> list[tuple[float, float]]:
    """CCW 2D trapezoidal involute-chord internal profile with internal tooth 0 centered on +X.

    Tooth spaces are centered at (i + 0.5) * 2*pi/teeth.
    """
    alpha = math.radians(pressure_angle_deg)
    inv_alpha = math.tan(alpha) - alpha
    r_p = module * teeth / 2.0
    r_b = r_p * math.cos(alpha)
    r_a = r_p - 1.0 * module  # inner tip radius of internal teeth
    r_f = r_p + 1.25 * module  # outer root radius of tooth spaces

    half_pitch = math.pi / teeth
    # Space widened by backlash / 2 at pitch circle
    phi_p_space = half_pitch / 2.0 + backlash / (4.0 * r_p)
    phi_b_space = phi_p_space + inv_alpha
    phi_tip = phi_b_space - _involute_angle(max(r_a, r_b), r_b)
    phi_root = phi_b_space - _involute_angle(r_f, r_b)

    pts: list[tuple[float, float]] = []
    pitch_angle = 2.0 * math.pi / teeth

    for i in range(teeth):
        sc = (i + 0.5) * pitch_angle
        pts.append(_polar(r_a, sc - phi_tip))
        pts.append(_polar(r_f, sc - phi_root))
        pts.append(_polar(r_f, sc + phi_root))
        pts.append(_polar(r_a, sc + phi_tip))

    return pts


def _make_bearing(id_mm: float, od_mm: float, width_mm: float, z_bot: float) -> Part:
    """Revolved ball bearing silhouette with recessed shields and inner/outer races."""
    r_in = id_mm / 2.0
    r_out = od_mm / 2.0
    radial = r_out - r_in
    race_w = radial * 0.28
    recess = min(0.8, width_mm * 0.12)
    z0 = z_bot
    z1 = z_bot + width_mm

    # Profile in XZ plane (local X = radius, local Y = Z)
    prof = [
        (r_in, z0),
        (r_in + race_w, z0),
        (r_in + race_w, z0 + recess),
        (r_out - race_w, z0 + recess),
        (r_out - race_w, z0),
        (r_out, z0),
        (r_out, z1),
        (r_out - race_w, z1),
        (r_out - race_w, z1 - recess),
        (r_in + race_w, z1 - recess),
        (r_in + race_w, z1),
        (r_in, z1),
    ]
    return Sketch(Plane.xz()).polygon(prof).revolve((0.0, 0.0, 0.0), Z, 360.0)


def _make_bolt_with_nut(
    shank_d: float,
    flange_total_h: float,
    z_bot_flange: float,
    head_d: float,
    head_h: float,
    nut_af: float,
    nut_h: float,
) -> tuple[Part, Part]:
    """Socket-head cap screw entering from +Z and mating hex nut at -Z."""
    z_top_flange = z_bot_flange + flange_total_h
    shank_len = flange_total_h + nut_h + 1.5
    z_shank_bot = z_top_flange - shank_len

    head = Part.cylinder(head_d / 2.0, head_h, Plane.xy(z_top_flange))
    # Hex socket recess in head
    hex_r = head_d * 0.25
    hex_pts = [_polar(hex_r, k * math.pi / 3.0) for k in range(6)]
    socket = Sketch(Plane.xy(z_top_flange + head_h - head_h * 0.55)).polygon(hex_pts).extrude(head_h * 0.6)
    shank = Part.cylinder(shank_d / 2.0, shank_len, Plane.xy(z_shank_bot))
    bolt = (head | shank) - socket

    # Hex nut seated against bottom face of lower flange
    nut_r = nut_af / math.sqrt(3.0)
    nut_pts = [_polar(nut_r, k * math.pi / 3.0) for k in range(6)]
    nut_body = Sketch(Plane.xy(z_bot_flange - nut_h)).polygon(nut_pts).extrude(nut_h)
    nut_bore = Part.cylinder(shank_d / 2.0 + 0.05, nut_h + 2.0, Plane.xy(z_bot_flange - nut_h - 1.0))
    nut = nut_body - nut_bore
    return bolt, nut


def build(p: PARAMS) -> Assembly:
    # --- Validate planetary assembly conditions ---
    if p.sun_teeth + 2 * p.planet_teeth != p.ring_teeth:
        raise ValueError(
            f"Assembly condition violated: sun({p.sun_teeth}) + 2*planet({p.planet_teeth}) != ring({p.ring_teeth})"
        )
    if (p.sun_teeth + p.ring_teeth) % p.planet_count != 0:
        raise ValueError(
            f"Equally spaced planets require (sun + ring) % planet_count == 0"
        )

    # --- Derived key dimensions ---
    m = p.module
    z_s, z_p, z_r = p.sun_teeth, p.planet_teeth, p.ring_teeth
    n_p = p.planet_count
    center_dist = m * (z_s + z_p) / 2.0

    r_sun_tip = m * (z_s / 2.0 + 1.0)
    r_planet_tip = m * (z_p / 2.0 + 1.0)
    r_ring_tip = m * (z_r / 2.0 - 1.0)
    r_ring_root = m * (z_r / 2.0 + 1.25)

    ring_od = 2.0 * (r_ring_root + p.ring_rim_thickness)
    r_ring_od = ring_od / 2.0

    housing_od = ring_od + 2.0 * p.housing_wall
    r_housing_od = housing_od / 2.0

    flange_od = housing_od + 2.0 * p.flange_width
    r_flange_od = flange_od / 2.0

    bolt_circle_d = housing_od + p.flange_width
    r_bcd = bolt_circle_d / 2.0

    # Tiny mechanical fit gap for zero-overlap mating fits (20 um)
    fit_gap = 0.02
    pin_run_gap = 0.06  # radial running clearance for planet gear on pin
    clr = p.running_clearance

    # --- Axial (Z) stack-up around gear midplane Z = 0 ---
    z_gear_bot = -p.face_width / 2.0
    z_gear_top = +p.face_width / 2.0
    z_split = z_gear_top  # Split plane at top of ring gear

    # Carrier plates (straddle-mounted)
    z_cb_top = z_gear_bot - clr
    z_cb_bot = z_cb_top - p.carrier_plate_thickness
    z_ct_bot = z_gear_top + clr
    z_ct_top = z_ct_bot + p.carrier_plate_thickness

    # Housing internal cavity floor & ceiling
    z_base_cavity_floor = z_cb_bot - clr
    z_cover_cavity_ceil = z_ct_top + clr

    # Housing outer end-wall faces
    z_base_body_bot = z_base_cavity_floor - p.housing_wall
    z_cover_body_top = z_cover_cavity_ceil + p.housing_wall

    # Bearing seats (recessed with 2.0 mm retaining shoulders inside housing)
    brg_lip = 2.0
    z_in_brg_top = z_base_cavity_floor - brg_lip
    z_in_brg_bot = z_in_brg_top - p.input_bearing_w
    z_out_brg_bot = z_cover_cavity_ceil + brg_lip
    z_out_brg_top = z_out_brg_bot + p.output_bearing_w

    # Bearing boss outer Z extremes (ensure bosses enclose bearings completely)
    z_base_boss_bot = min(z_base_body_bot, z_in_brg_bot)
    z_cover_boss_top = max(z_cover_body_top, z_out_brg_top)

    # Shaft axial extents
    z_in_shaft_bot = z_base_boss_bot - p.input_shaft_ext
    z_in_shaft_top = z_gear_top  # flush with sun gear top, clr below top carrier plate
    z_out_shaft_bot = z_ct_bot   # engaged through full top carrier plate
    z_out_shaft_top = z_cover_boss_top + p.output_shaft_ext

    # Radial housing cavity inner bore (forms axial shelf for ring gear while clearing planet tips)
    r_planet_orbit_outer = center_dist + r_planet_tip
    # Keep at least max(1.0, clr + 0.3) radial clearance outside planet tips, and inside r_ring_od - 2.0
    r_cavity = min(r_ring_od - 2.5, max(r_planet_orbit_outer + max(1.0, clr + 0.3), r_ring_root + 0.5))

    # Carrier radial dimensions (clear of ring tips by at least max(2.0, clr + 1.0))
    r_pin = p.planet_pin_d / 2.0
    r_carrier_od = min(center_dist + r_pin + 4.5, r_ring_tip - max(2.0, clr + 1.0))
    r_carrier_in_bore = p.input_shaft_d / 2.0 + max(2.5, clr + 1.5)

    # Carrier bridge posts (between planets, clear of sun, planets, and ring)
    r_bridge_center = center_dist * 1.02
    r_bridge = min(3.8, (r_ring_tip - r_bridge_center) - max(2.0, clr + 1.0))

    # --- 1. Sun Gear ---
    with feature("sun_gear"):
        sun_pts = _external_gear_points(z_s, m, p.pressure_angle_deg, p.backlash)
        sun_gear = (
            Sketch(Plane.xy(z_gear_bot))
            .polygon(sun_pts)
            .circle_hole(p.input_shaft_d / 2.0 + fit_gap)
            .extrude(p.face_width)
        )

    # --- 2. Planet Gear Prototype ---
    with feature("planet_gear"):
        planet_pts = _external_gear_points(z_p, m, p.pressure_angle_deg, p.backlash)
        planet_proto = (
            Sketch(Plane.xy(z_gear_bot))
            .polygon(planet_pts)
            .circle_hole(r_pin + pin_run_gap)
            .extrude(p.face_width)
        )

    # --- 3. Internal Ring Gear ---
    with feature("ring_gear"):
        ring_inner_pts = _internal_gear_points(z_r, m, p.pressure_angle_deg, p.backlash)
        ring_gear = (
            Sketch(Plane.xy(z_gear_bot))
            .circle(r_ring_od)
            .hole(Sketch(Plane.xy(z_gear_bot)).polygon(ring_inner_pts))
            .extrude(p.face_width)
        )
        # If planet tooth count is odd, planet 0 presents a tooth at +X, so rotate ring by half a tooth pitch
        if z_p % 2 == 1:
            ring_gear = ring_gear.rotate(Z, 180.0 / z_r)

    # --- 4. Planet Carrier (monolithic straddle-mounted cage) ---
    with feature("carrier"):
        # Bottom carrier plate (with central clearance bore for input shaft + planet pin holes)
        cb_sketch = Sketch(Plane.xy(z_cb_bot)).circle(r_carrier_od).circle_hole(r_carrier_in_bore)
        for k in range(n_p):
            ang = k * 2.0 * math.pi / n_p
            cb_sketch.circle_hole(r_pin + fit_gap, _polar(center_dist, ang))
        cb_plate = cb_sketch.extrude(p.carrier_plate_thickness)

        # Top carrier plate (with central bore for output shaft + planet pin holes)
        ct_sketch = Sketch(Plane.xy(z_ct_bot)).circle(r_carrier_od).circle_hole(p.output_shaft_d / 2.0 + fit_gap)
        for k in range(n_p):
            ang = k * 2.0 * math.pi / n_p
            ct_sketch.circle_hole(r_pin + fit_gap, _polar(center_dist, ang))
        ct_plate = ct_sketch.extrude(p.carrier_plate_thickness)

        # 3 spacer bridges connecting bottom and top carrier plates midway between planets
        bridge_h = z_ct_bot - z_cb_top + 1.0  # slight overlap into plates for clean union
        bridges = []
        for k in range(n_p):
            ang = (k + 0.5) * 2.0 * math.pi / n_p
            bx, by = _polar(r_bridge_center, ang)
            bridges.append(
                Part.cylinder(r_bridge, bridge_h, Plane.xy(z_cb_top - 0.5)).translate(bx, by, 0.0)
            )
        carrier = cb_plate.union(ct_plate, *bridges)

    # --- 5. Planet Pin Prototype ---
    with feature("planet_pin"):
        pin_len = z_ct_top - z_cb_bot
        pin_proto = Part.cylinder(r_pin, pin_len, Plane.xy(z_cb_bot))

    # --- 6. Input Shaft ---
    with feature("input_shaft"):
        in_len = z_in_shaft_top - z_in_shaft_bot
        input_shaft = Part.cylinder(p.input_shaft_d / 2.0, in_len, Plane.xy(z_in_shaft_bot))
        # Subtle D-flat on protruding lower end for coupling/drive
        flat_len = max(6.0, p.input_shaft_ext * 0.6)
        flat_depth = 1.0
        flat_cut = Part.box(
            p.input_shaft_d, p.input_shaft_d, flat_len,
            Plane.xy(z_in_shaft_bot - 0.5),
            centered=(False, True, False),
        ).translate(p.input_shaft_d / 2.0 - flat_depth, 0.0, 0.0)
        input_shaft = input_shaft - flat_cut
        # Chamfer bottom outer edge
        bot_edges = input_shaft.edges().bottom()
        if bot_edges:
            input_shaft = input_shaft.chamfer(bot_edges, 0.5)

    # --- 7. Output Shaft ---
    with feature("output_shaft"):
        out_len = z_out_shaft_top - z_out_shaft_bot
        output_shaft = Part.cylinder(p.output_shaft_d / 2.0, out_len, Plane.xy(z_out_shaft_bot))
        # Keyway flat on protruding upper end for driven load
        out_flat_len = max(8.0, p.output_shaft_ext * 0.65)
        out_flat_depth = 1.2
        out_flat_cut = Part.box(
            p.output_shaft_d, p.output_shaft_d, out_flat_len,
            Plane.xy(z_out_shaft_top - out_flat_len + 0.5),
            centered=(False, True, False),
        ).translate(p.output_shaft_d / 2.0 - out_flat_depth, 0.0, 0.0)
        output_shaft = output_shaft - out_flat_cut
        top_edges = output_shaft.edges().top()
        if top_edges:
            output_shaft = output_shaft.chamfer(top_edges, 0.6)

    # --- 8. Bearings (6000 input & 6001 output) ---
    with feature("input_bearing"):
        input_bearing = _make_bearing(
            p.input_shaft_d + 2.0 * fit_gap,
            p.input_bearing_od - 2.0 * fit_gap,
            p.input_bearing_w - 2.0 * fit_gap,
            z_in_brg_bot + fit_gap,
        )

    with feature("output_bearing"):
        output_bearing = _make_bearing(
            p.output_shaft_d + 2.0 * fit_gap,
            p.output_bearing_od - 2.0 * fit_gap,
            p.output_bearing_w - 2.0 * fit_gap,
            z_out_brg_bot + fit_gap,
        )

    # --- 9. Housing Base (lower shell + lower flange + ring pocket + 6000 bearing boss) ---
    with feature("housing_base"):
        base_body_h = z_split - z_base_body_bot
        base_body = Part.cylinder(r_housing_od, base_body_h, Plane.xy(z_base_body_bot))
        base_flange = Part.cylinder(r_flange_od, p.flange_thickness, Plane.xy(z_split - p.flange_thickness))
        r_in_boss = p.input_bearing_od / 2.0 + p.housing_wall
        base_boss = Part.cylinder(
            r_in_boss, z_base_cavity_floor - z_base_boss_bot, Plane.xy(z_base_boss_bot)
        )
        base_outer = base_body.union(base_flange, base_boss)

        # Internal cavities to cut:
        # 1. Ring gear cylindrical pocket (Z = [z_gear_bot - fit_gap, z_split + 1])
        ring_pocket = Part.cylinder(
            r_ring_od + fit_gap, (z_split - z_gear_bot) + 1.0 + fit_gap, Plane.xy(z_gear_bot - fit_gap)
        )
        # 2. Lower carrier cavity (Z = [z_base_cavity_floor, z_gear_bot + 1])
        lower_cavity = Part.cylinder(
            r_cavity, (z_gear_bot - z_base_cavity_floor) + 1.0, Plane.xy(z_base_cavity_floor)
        )
        # 3. Input shaft clearance bore through retaining lip
        r_in_shaft_clear = p.input_shaft_d / 2.0 + max(2.0, clr + 1.0)
        in_shaft_bore = Part.cylinder(
            r_in_shaft_clear,
            (z_base_cavity_floor - z_base_boss_bot) + 2.0,
            Plane.xy(z_base_boss_bot - 1.0),
        )
        # 4. Input bearing 6000 seat bore
        in_brg_seat = Part.cylinder(
            p.input_bearing_od / 2.0,
            (z_in_brg_top - z_base_boss_bot) + 1.0,
            Plane.xy(z_base_boss_bot - 1.0),
        )
        # 5. 6x bolt clearance holes on bolt circle
        base_bolt_holes = [
            Part.cylinder(
                p.bolt_hole_d / 2.0,
                p.flange_thickness + 2.0,
                Plane.xy(z_split - p.flange_thickness - 1.0),
            ).translate(*_polar(r_bcd, k * 2.0 * math.pi / p.bolt_count), 0.0)
            for k in range(p.bolt_count)
        ]

        housing_base = base_outer.cut(
            ring_pocket, lower_cavity, in_shaft_bore, in_brg_seat, *base_bolt_holes
        )

    # --- 10. Housing Cover (upper shell + upper flange + ring clamp lip + 6001 bearing boss) ---
    with feature("housing_cover"):
        cover_body_h = z_cover_body_top - z_split
        cover_body = Part.cylinder(r_housing_od, cover_body_h, Plane.xy(z_split))
        cover_flange = Part.cylinder(r_flange_od, p.flange_thickness, Plane.xy(z_split))
        r_out_boss = p.output_bearing_od / 2.0 + p.housing_wall
        cover_boss = Part.cylinder(
            r_out_boss, z_cover_boss_top - z_cover_cavity_ceil, Plane.xy(z_cover_cavity_ceil)
        )
        cover_outer = cover_body.union(cover_flange, cover_boss)

        # Internal cavities to cut:
        # 1. Upper carrier cavity (leaves axial clamping lip over ring gear rim at z_split)
        upper_cavity = Part.cylinder(
            r_cavity, (z_cover_cavity_ceil - z_split) + 1.0, Plane.xy(z_split - 1.0)
        )
        # 2. Output shaft clearance bore through retaining lip
        r_out_shaft_clear = p.output_shaft_d / 2.0 + max(2.0, clr + 1.0)
        out_shaft_bore = Part.cylinder(
            r_out_shaft_clear,
            (z_cover_boss_top - z_cover_cavity_ceil) + 2.0,
            Plane.xy(z_cover_cavity_ceil - 1.0),
        )
        # 3. Output bearing 6001 seat bore
        out_brg_seat = Part.cylinder(
            p.output_bearing_od / 2.0,
            (z_cover_boss_top - z_out_brg_bot) + 1.0,
            Plane.xy(z_out_brg_bot),
        )
        # 4. 6x bolt clearance holes on bolt circle
        cover_bolt_holes = [
            Part.cylinder(
                p.bolt_hole_d / 2.0,
                p.flange_thickness + 2.0,
                Plane.xy(z_split - 1.0),
            ).translate(*_polar(r_bcd, k * 2.0 * math.pi / p.bolt_count), 0.0)
            for k in range(p.bolt_count)
        ]

        housing_cover = cover_outer.cut(
            upper_cavity, out_shaft_bore, out_brg_seat, *cover_bolt_holes
        )

    # --- 11. Flange Fasteners (6x M4 socket-head bolts & hex nuts) ---
    with feature("fasteners"):
        bolt_shank_d = min(4.0, p.bolt_hole_d - 0.3)
        bolt_proto, nut_proto = _make_bolt_with_nut(
            shank_d=bolt_shank_d,
            flange_total_h=2.0 * p.flange_thickness,
            z_bot_flange=z_split - p.flange_thickness,
            head_d=bolt_shank_d * 1.75,
            head_h=bolt_shank_d,
            nut_af=bolt_shank_d * 1.75,
            nut_h=bolt_shank_d * 0.8,
        )

    # --- Assemble all components ---
    asm = Assembly("planetary_gearbox_5_to_1")

    # Distinct engineering palette (RGB 0..1)
    c_sun = (0.85, 0.58, 0.18)       # Brass/gold hardened sun gear
    c_planet = (0.28, 0.56, 0.80)    # Steel blue planet gears
    c_ring = (0.58, 0.34, 0.28)      # Bronze/dark copper internal ring
    c_carrier = (0.36, 0.68, 0.44)   # Machined green-tinted alloy carrier
    c_shaft = (0.76, 0.79, 0.83)     # Bright machined steel shafts & pins
    c_bearing = (0.32, 0.35, 0.40)   # Dark bearing steel
    c_base = (0.48, 0.53, 0.58)      # Cast aluminum housing base
    c_cover = (0.60, 0.65, 0.70)     # Lighter aluminum housing cover
    c_bolt = (0.22, 0.24, 0.28)      # Black-oxide fasteners

    asm.add("housing_base", housing_base, color=c_base)
    asm.add("housing_cover", housing_cover, color=c_cover)
    asm.add("ring_gear", ring_gear, color=c_ring)
    asm.add("sun_gear", sun_gear, color=c_sun)
    asm.add("carrier", carrier, color=c_carrier)
    asm.add("input_shaft", input_shaft, color=c_shaft)
    asm.add("output_shaft", output_shaft, color=c_shaft)
    asm.add("input_bearing", input_bearing, color=c_bearing)
    asm.add("output_bearing", output_bearing, color=c_bearing)

    # Place 3 planet gears and 3 planet pins with exact meshing phase
    # Sun has a tooth at 0 deg; planet 0 needs a space at 180 deg.
    delta0_deg = (180.0 / z_p) if (z_p % 2 == 0) else 0.0
    for k in range(n_p):
        theta_deg = k * 360.0 / n_p
        theta_rad = math.radians(theta_deg)
        px, py = _polar(center_dist, theta_rad)
        planet_rot_deg = delta0_deg + theta_deg * (1.0 + z_s / z_p)
        asm.add_instance(
            f"planet_{k + 1}",
            planet_proto,
            translate=(px, py, 0.0),
            rotate=(Z, planet_rot_deg),
            color=c_planet,
        )
        asm.add_instance(
            f"planet_pin_{k + 1}",
            pin_proto,
            translate=(px, py, 0.0),
            color=c_shaft,
        )

    # Place 6 flange bolts and nuts
    for k in range(p.bolt_count):
        bx, by = _polar(r_bcd, k * 2.0 * math.pi / p.bolt_count)
        asm.add_instance(f"bolt_{k + 1}", bolt_proto, translate=(bx, by, 0.0), color=c_bolt)
        asm.add_instance(f"nut_{k + 1}", nut_proto, translate=(bx, by, 0.0), color=c_bolt)

    # --- Engineering verification assertions ---
    ratio = 1.0 + z_r / z_s
    expect_custom(
        "reduction_ratio_5_to_1",
        math.isclose(ratio, 5.0, rel_tol=1e-6),
        "Planetary ratio 1 + ring/sun",
        ratio,
        5.0,
    )
    expect_bbox(ring_gear, (ring_od, ring_od, p.face_width), tol=0.1, name="ring_gear_bbox")
    expect_bbox(housing_base, (flange_od, flange_od, z_split - z_base_boss_bot), tol=0.1, name="housing_base_bbox")
    expect_bbox(housing_cover, (flange_od, flange_od, z_cover_boss_top - z_split), tol=0.1, name="housing_cover_bbox")

    # Running clearances (>= 0.3 mm required by spec)
    min_req = 0.3
    expect_clearance("carrier", "ring_gear", min_req, name="clearance_carrier_ring")
    expect_clearance("carrier", "housing_base", min_req, name="clearance_carrier_base")
    expect_clearance("carrier", "housing_cover", min_req, name="clearance_carrier_cover")
    expect_clearance("sun_gear", "housing_base", min_req, name="clearance_sun_base")
    expect_clearance("sun_gear", "housing_cover", min_req, name="clearance_sun_cover")
    expect_clearance("planet_1", "housing_base", min_req, name="clearance_planet1_base")
    expect_clearance("planet_1", "housing_cover", min_req, name="clearance_planet1_cover")
    expect_clearance("input_shaft", "housing_base", min_req, name="clearance_in_shaft_base")
    expect_clearance("output_shaft", "housing_cover", min_req, name="clearance_out_shaft_cover")

    return asm
