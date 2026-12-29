from math import cos, radians, sin

from cad.dsl import Assembly, Param, Params, Part, Sketch, Y, feature


class PARAMS(Params):
    upper_span = Param(160.0, 130, 210)
    jaw_opening = Param(20.0, 5, 50)
    shoulder_angle_deg = Param(30.0, 10, 65, unit="deg")


def link(span):
    profile = Sketch().slot(span + 20, 20, (span / 2, 0))
    return (
        profile.circle_hole(4)
        .circle_hole(4, (span, 0))
        .extrude(12)
        .rotate((1, 0, 0), 90)
    )


def build(params: PARAMS) -> Assembly:
    a = Assembly()
    with feature("turntable"):
        a.add("base", Part.cylinder(45, 12))
        a.add_instance("turntable", Part.cylinder(32, 8), (0, 0, 12))
        pivot = Part.cylinder(4, 24).rotate((1, 0, 0), 90)
        shoulder = Part.box(24, 12, 60).translate(-12, -12, 20)
        a.add("shoulder", shoulder.cut(pivot.translate(0, 12, 70)))
        a.add_instance("shoulder_pin", pivot, (0, 12, 70))
    with feature("articulation"):
        angle = params.shoulder_angle_deg
        span = params.upper_span
        x, z = span * cos(radians(angle)), 70 + span * sin(radians(angle))
        a.add_instance("upper", link(span), (0, 12, 70), (Y, -angle))
        a.add_instance("elbow_pin", pivot, (x, 12, z))
        a.add_instance(
            "forearm",
            link(100).union(Part.box(5, 12, 12).translate(105, -12, -6)),
            (x, 0, z),
        )
    with feature("parallel gripper"):
        a.add_instance("palm", Part.box(12, 70, 20), (x + 110, -35, z - 10))
        for name, y in (
            ("left", -params.jaw_opening / 2 - 6),
            ("right", params.jaw_opening / 2),
        ):
            a.add_instance(name, Part.box(35, 6, 16), (x + 122, y, z - 8))
    return a
