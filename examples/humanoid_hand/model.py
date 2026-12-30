"""R21 • Right hand. mm, degrees. Wrist face Z=0, fingers +Z, palm +Y,
thumb -X (radial). Local +Z always goes from one axle to the next.
Bond the wrist neck, knuckle sockets and thenar bracket to the chassis.
Use plain reamed tang bearings and retain the shafts in the fork cheeks.
Remote antagonistic capstans, paired cable ends wound in opposite senses
on a bonded drum per axis. Thin flexible liners between rigid fairleads,
cables, adhesive, threads and forearm equipment are outside the solid BOM.
"""

from functools import partial
from math import cos, pi, sin

from cad.dsl import (
    AL_6061,
    STEEL_304,
    TPU_95A,
    Assembly,
    Joint,
    Param,
    Params,
    Part,
    Plane,
    Sketch,
    X,
    Y,
    Z,
    expect_bbox,
    expect_custom,
    expect_min_clearance,
    expect_no_interference,
    mat4_multiply,
)
from cad.dsl import mat4_rotate_axis_deg as rot
from cad.dsl import mat4_translate as T
from cad.dsl.prototypes import build_prototypes

FRAME = (0.18, 0.26, 0.34)
SHELL = (0.73, 0.81, 0.85)
JOINT = (0.32, 0.44, 0.54)
ALLOY = (0.65, 0.72, 0.77)
DRUM = (1.0, 0.48, 0.08)
GRIP = (0.06, 0.38, 0.4)

# Allow for retaining compound around each pin and adhesive between faces.
PIN_FIT = 0.035
BOND = 0.06
CARRIER = 16

# x, splay height, proximal, middle, distal, half fork span
RAYS = {
    "index": (-31, 87, 37, 24, 21, 8.3),
    "middle": (-10, 89, 40, 26, 22, 8.5),
    "ring": (11, 86, 37, 25, 21, 8.1),
    "pinky": (31, 81, 31, 20, 18, 7.3),
}
# Splay, MCP, PIP, DIP. Thumb uses CMC sweep and elevation,
# MCP transverse and flexion, IP flexion.
POSES = {
    "open": [
        (-6, 5, 9, 5),
        (-2, 4, 8, 4),
        (3, 7, 11, 6),
        (8, 10, 14, 7),
        (-49, 60, -14, 24, 18),
    ],
    "fist": [(0, 80, 90, 65)] * 4 + [(34, 22, 14, 43, 72)],
    "pinch": [
        (-8.13, 38.3, 72.09, 37.1),
        (-1, 24, 35, 18),
        (2, 32, 45, 22),
        (6, 40, 51, 27),
        (-14.76, 48.25, 3.43, 33.34, 35.34),
    ],
    "opposition": [
        (-5, 9, 12, 6),
        (-2, 15, 21, 10),
        (0.61, 49.57, 70.08, 47.16),
        (7, 25, 30, 14),
        (25.11, 29.29, 27.52, 33.05, 36.53),
    ],
}
FINGER = (("splay", -17, 17), ("mcp", -10, 90), ("pip", 0, 100), ("dip", 0, 80))
THUMB = (
    ("sweep", -50, 70),
    ("elevation", -10, 65),
    ("spread", -30, 35),
    ("mcp", -10, 70),
    ("ip", 0, 80),
)


class PARAMS(Params):
    pose = Param("open", choices=tuple(POSES), unit="")
    pin_diameter = Param(3.0, 2.6, 3.3)
    joint_clearance = Param(
        0.24, 0.2, 0.35, description="Radial journal and axial fork gap"
    )
    palm_width = Param(84.0, 83.0, 87.0)


def box(w, d, z0, z1, x=0, y=0):
    return Part.box(
        w, d, z1 - z0, Plane((x, y, z0), Z, X), centered=(True, True, False)
    )


def drill(r, a, b, x=0, y=0):
    return Part.cylinder(r, b - a, Plane((x, y, a), Z, X))


def cross(r, a, b):
    return Part.cylinder(r, b - a, Plane((a, 0, 0), X, Y))


def rounded(part, r):
    return part.fillet(part.edges(), r)


def build(p):
    hand = Assembly("R21")
    gap = p.joint_clearance
    r = p.pin_diameter / 2

    # Hinge stock in the X-axis fixture. Half-round ends and straight
    # shoulders are one extrusion, so no seams through a journal.
    def lug(x, width, length, bore):
        s = Sketch(Plane((x, 0, 0), X, Y))
        h = 4.4
        return (
            s.move_to(-h, length)
            .line_to(-h, 0)
            .arc_to((0, -h if length > 0 else h), (h, 0))
            .line_to(h, length)
            .close()
            .circle_hole(bore)
            .extrude(width)
        )

    def fork(w):
        # Bonded axle seats with 0.035 mm retaining compound clearance.
        a = 4.8 + gap
        return (lug(-w, w - a, -9, r + PIN_FIT), lug(a, w - a, -9, r + PIN_FIT))

    # Revolved V rim, free of both ears. Bond to moving tang face.
    def make_drum():
        drum = Part.revolve(
            Sketch(Plane.xy()).polygon(
                [
                    (2.7 + BOND, r + gap),
                    (4.8, r + gap),
                    (4.8, 4.35),
                    (4.38, 4.35),
                    (3.92, 3.62),
                    (3.62, 3.62),
                    (3.16, 4.35),
                    (2.7 + BOND, 4.35),
                ]
            ),
            (0, 0, 0),
            X,
        )
        return (drum,)

    def axle(w):
        pin = cross(r, -w - 0.32, w + 0.32)
        return (pin.chamfer(pin.edges().circular(), 0.22),)

    # For transverse hinges rotate the complete machining fixture by 90°.
    def fixture_angle(axis):
        return 90 if axis == Y else 0

    def fixture(axis):
        return rot(Z, fixture_angle(axis))

    def link(L, w, in_axis, out_axis):
        root = lug(-4.8, 7.5, 9, r + gap).transform(fixture(in_axis))
        if not out_axis:
            # Separate overmould cut from the same rounded blank.
            tip = box(2 * w - 1, 2 * w - 1, 5.7, L)
            tip = tip.fillet(tip.edges().parallel_to(Z), 4.6)
            tip = tip.fillet(tip.edges().top(), 4.4)
            split = box(25, 25, L - 5, L + 1)
            return root.union(tip.cut(split)), tip.intersect(split).translate(
                0, 0, BOND
            )
        end = mat4_multiply(T(0, 0, L), fixture(out_axis))
        ears = [e.transform(end) for e in fork(w)]
        if L == CARRIER:
            core = rounded(box(11, 11, 5.25, 10.75), 1.55)
        else:
            core = rounded(box(2 * w - 0.4, 11.8, 6.15, L - 6.15), 2.6)
        # Through fairleads on each side of the web for distal cables.
        body = root.union(core, *ears)
        if L != CARRIER:
            body = body.cut(
                *(
                    drill(0.78, -5, L - 4, x, y)
                    for x in (-3.77, 3.77)
                    for y in (-4.48, 4.48)
                )
            )
        return (body,)

    def ray(name, parent):
        lengths, axes, w = digits[name]
        thumb = name == "thumb"
        limits = THUMB if thumb else FINGER
        names = (
            ("cmc_carrier", "metacarpal", "mcp_carrier", "proximal", "distal")
            if thumb
            else ("carrier", "proximal", "middle", "distal")
        )
        origin = (0, 0, 0)
        for i, (axis, length, (key, lo, hi), segment) in enumerate(
            zip(axes, lengths, limits, names, strict=True)
        ):
            label = name + "_" + key
            child = name + "_" + segment
            part, *pads = prototypes[link_key(length, w, axes, i)]
            hand.add(
                child,
                part.with_material(AL_6061),
                color=JOINT if length == CARRIER else SHELL,
                group=name,
            )
            # The axle stays in the upstream fork. The drum turns with the tang.
            hand.add_instance(
                label + "_axle",
                prototypes["axle", w][0].with_material(STEEL_304),
                origin,
                (Z, fixture_angle(axis)),
                ALLOY,
                parent=parent,
            )
            direction = Y if axis == Y and not thumb else tuple(-v for v in axis)
            hand.add_joint(
                Joint(
                    label,
                    parent,
                    child,
                    kind="revolute",
                    origin=origin,
                    axis=direction,
                    limits=(lo, hi),
                )
            )
            hand.add(
                label + "_drum",
                drum.with_material(AL_6061),
                fixture(axis),
                DRUM,
                parent=child,
            )
            if pads:
                hand.add(
                    name + "_pad",
                    pads[0].with_material(TPU_95A),
                    color=GRIP,
                    parent=child,
                )
            parent, origin = child, (0, 0, length)

    def make_socket(w, z):
        mount = box(15, 16, 71 + BOND - z, -5.6)
        mount = mount.fillet(mount.edges().parallel_to(Z), 2)
        ears = [e.transform(fixture(Y)) for e in fork(w)]
        socket = mount.union(*ears).cut(drill(1.8, 69 - z, -5, 0, 2.9))
        return (socket,)

    def make_thenar():
        bracket = box(17, 3.5 - BOND, -10, 10, 0, -8.25 + BOND / 2)
        bracket = bracket.cut(Part.cylinder(2, 7, Plane((4, -11, 0), Y, X)))
        bracket = bracket.rotate(Z, -172).rotate(X, -90)
        bracket = bracket.union(*(e.transform(fixture(Y)) for e in fork(8.5)))
        return (bracket,)

    def link_key(length, w, axes, i):
        return length, w, axes[i], axes[i + 1] if i + 1 < len(axes) else None

    digits = {
        name: ((CARRIER, proximal, middle, distal), (Y, X, X, X), w)
        for name, (_, _, proximal, middle, distal, w) in RAYS.items()
    }
    digits["thumb"] = ((CARRIER, 21, CARRIER, 20, 18), (Y, X, Y, X, X), 8.5)

    # Schedule the two large palm plates and drilled links first. Identical
    # links, axles and drums need only one prototype across all five digits.
    palm_jobs = palm_factories(p)
    plates = {key: palm_jobs.pop(key) for key in ("chassis", "service_lid")}
    drilled, other_links = {}, {}
    fixtures = {"thenar": make_thenar, "drum": make_drum}
    for name, (lengths, axes, w) in digits.items():
        if name != "thumb":
            fixtures[name] = partial(make_socket, w, RAYS[name][1])
        fixtures["axle", w] = partial(axle, w)
        for i, length in enumerate(lengths):
            key = link_key(length, w, axes, i)
            jobs = drilled if length != CARRIER and i + 1 < len(axes) else other_links
            jobs[key] = partial(link, *key)

    prototypes = build_prototypes(plates | drilled | other_links | palm_jobs | fixtures)
    palm(hand, prototypes)
    (drum,) = prototypes["drum"]

    # Socket origins coincide with the first hinge of each digit.
    for name, (x, z, *_) in RAYS.items():
        (socket,) = prototypes[name]
        parent = name + "_socket"
        hand.add(parent, socket.with_material(AL_6061), T(x, 0, z), FRAME, group=name)
        ray(name, parent)

    # Clock the fixed CMC socket 8 degrees toward the ulna. Its local Y
    # points up the hand and its local Z points out of the palm.
    clocking = mat4_multiply(rot(Z, 172), rot(X, 90))
    (bracket,) = prototypes["thenar"]
    hand.add(
        "thenar",
        bracket.with_material(AL_6061),
        mat4_multiply(T(-32, 22, 41), clocking),
        JOINT,
        group="thumb",
    )
    ray("thumb", "thenar")

    for pose, rows in POSES.items():
        values = {}
        for digit, angles in zip((*RAYS, "thumb"), rows, strict=True):
            limits = THUMB if digit == "thumb" else FINGER
            for (key, _, _), angle in zip(limits, angles, strict=True):
                values[f"{digit}_{key}"] = angle
        hand.define_pose(pose, values)

    hand = hand.solve_pose(p.pose)
    target = {"pinch": "index", "opposition": "ring"}.get(p.pose)
    if target:
        distance = hand.check_clearance("thumb_pad", target + "_pad").distance
        expect_custom(
            target + "_gap", 0.1 < distance < 1, "Pad separation in mm", distance
        )
    expect_min_clearance(hand, PIN_FIT)
    expect_no_interference(hand)
    return hand


SCREWS = [(-31, 55), (31, 55), (-18, 23), (18, 23)]


def palm_factories(p):
    W = p.palm_width / 2

    def plate(points, y, depth, blend):
        shape = Sketch(Plane((0, y, 0), (0, -1, 0), X)).polygon(points).extrude(depth)
        shape = shape.fillet(shape.edges().parallel_to(Y), blend)
        return shape.fillet(shape.edges().perpendicular_to(Y), 1.4)

    def along_y(x, z, y, r, h):
        return Part.cylinder(r, h, Plane((x, y, z), Y, X))

    def ports():
        return [
            drill(2.45, -1, 21, x, y)
            for x, y in ((-12, 0), (-6, 0), (0, 0), (6, 0), (12, 0), (0, 6))
        ]

    def make_frame():
        outline = [(-25, 10), (25, 10), (W, 39), (W, 71), (-W, 71), (-W, 33)]
        frame = plate(outline, 12, 23, 5)
        # Dorsal service bay and integral lands for M2 screws.
        pocket = box(65, 22, 32, 65, 0, -4)
        pocket = pocket.fillet(pocket.edges().parallel_to(Y), 7)
        frame = frame.cut(pocket, box(38, 21, 17, 45, 0, -4))
        holes = []
        bosses = []
        for x, z in SCREWS:
            bosses.append(along_y(x, z, -11, 3.2, 19))
            holes.append(along_y(x, z, -13, 1.02, 12))
        outlets = [drill(1.8, 61, 73, x, 2.9) for x in (-31, -10, 11, 31)]
        frame = frame.union(*bosses).cut(
            *holes, *ports(), *outlets, along_y(-28, 41, 5, 2.6, 10)
        )
        return (frame,)

    def make_lid():
        lid = plate(
            [(-21, 14), (21, 14), (W - 2, 41), (W - 2, 69), (-W + 2, 69), (-W + 2, 36)],
            -11 - BOND,
            3.4,
            4,
        )

        for x, z in SCREWS:
            lid = lid.cut(
                along_y(x, z, -16, 1.16, 7), along_y(x, z, -16, 2.1, 3.6 - BOND)
            )
        # Radiused ventilation windows over the cable distribution bay.
        vents = [
            Sketch(Plane.xz(-10)).slot(h, 3.6, (x, 46), 90 - x * 0.44).extrude(7)
            for x, h in zip((-20, -10, 0, 10, 20), (17, 22, 26, 22, 17))
        ]
        lid = lid.cut(*vents)
        return (lid,)

    def make_screw():
        screw = drill(0.98, 0, 10).union(drill(1.86, -1.85, 0))
        screw = screw.cut(
            Sketch(Plane.xy(-2))
            .polygon(
                [(0.89 * cos(i * pi / 3), 0.89 * sin(i * pi / 3)) for i in range(6)]
            )
            .extrude(1.3)
        )
        return (screw,)

    def make_wrist():
        collar = drill(26, 0, 5).union(drill(17, 5, 10 - BOND))
        collar = collar.cut(
            *ports(),
            *(
                drill(2, -1, 6, 21.5 * cos(i * pi / 3), 21.5 * sin(i * pi / 3))
                for i in range(6)
            ),
        )
        return (collar,)

    def grip(outline):
        return (plate(outline, 15.5, 3.5 - BOND, 4),)

    factories = {
        "chassis": make_frame,
        "service_lid": make_lid,
        "screw": make_screw,
        "wrist": make_wrist,
    }
    # Replaceable palmar traction islands, flush bonded to the chassis.
    for name, outline in [
        ("heel", [(-16, 18), (19, 18), (33, 43), (30, 50), (-14, 42)]),
        ("transverse", [(-34, 58), (-14, 48), (33, 54), (33, 65), (-34, 65)]),
    ]:
        factories[name + "_grip"] = partial(grip, outline)
    return factories


def palm(hand, prototypes):
    def add(name, part, color, material=AL_6061):
        hand.add(name, part.with_material(material), color=color, group="palm")

    (screw,) = prototypes["screw"]
    for i, (x, z) in enumerate(SCREWS):
        hand.add_instance(
            "cover_M2_" + str(i),
            screw.with_material(STEEL_304),
            (x, -12.4 - 2 * BOND, z),
            (X, -90),
            ALLOY,
            group="palm",
        )
    for name in ("heel_grip", "transverse_grip"):
        add(name, prototypes[name][0], GRIP, TPU_95A)
    add("chassis", prototypes["chassis"][0], FRAME)
    add("service_lid", prototypes["service_lid"][0], SHELL)
    (collar,) = prototypes["wrist"]
    add("wrist", collar, JOINT)
    expect_bbox(collar, (52, 52, 10 - BOND))
