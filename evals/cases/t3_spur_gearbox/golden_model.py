from math import cos, sin, tau

from cad.dsl import Assembly, Param, Params, Part, Sketch, Z, feature


class PARAMS(Params):
    input_teeth = Param(20, 18, 30, unit="teeth")
    output_teeth = Param(40, 36, 64, unit="teeth")
    module = Param(2.0, 1.5, 2.5)
    input_angle_deg = Param(0.0, -360, 360, unit="deg")


def gear(teeth, module):
    # Trapezoidal teeth with root clearance and backlash at the pitch circle.
    pitch = teeth * module / 2
    points = []
    for i in range(teeth):
        for offset, height in [(-0.33, -1.25), (-0.105, 1), (0.105, 1), (0.33, -1.25)]:
            angle = tau * (i + offset) / teeth
            r = pitch + height * module
            points.append((r * cos(angle), r * sin(angle)))
    return Sketch().polygon(points).circle_hole(5).extrude(10)


def build(params: PARAMS) -> Assembly:
    a = Assembly()
    n, m = params.input_teeth, params.output_teeth
    d = params.module * (n + m) / 2
    left = -params.module * (n / 2 + 1) - 6
    side = params.module * (m / 2 + 1) + 6
    width = d + side - left
    with feature("frame"):
        base = Part.box(width, 2 * side, 4).translate(left, -side, 0)
        holes = [
            Part.cylinder(2, 6).translate(x, y, -1)
            for x in (left + 6, d + side - 6)
            for y in (-side + 6, side - 6)
        ]
        a.add("base", base.cut(*holes))
        plate = Part.box(d + 24, 22, 4).translate(-12, -11, 0)
        plate = plate.cut(*(Part.cylinder(5.2, 6).translate(x, 0, -1) for x in (0, d)))
        a.add_instance("lower", plate, (0, 0, 4))
        for i, y in enumerate((-side + 2, side - 2)):
            a.add_instance(f"post_{i}", Part.box(8, 4, 22), (d / 2 - 4, y - 2, 4))
        bridge = Part.box(8, 2 * side, 4).translate(d / 2 - 4, -side, 26)
        a.add("upper", bridge.union(plate.translate(0, 0, 26)))
    with feature("mesh"):
        angle = params.input_angle_deg
        a.add_instance("input", gear(n, params.module), (0, 0, 12), (Z, angle))
        a.add_instance(
            "output",
            gear(m, params.module),
            (d, 0, 12),
            (Z, 180 + 180 / m - angle * n / m),
        )
    with feature("shafts"):
        shaft = Part.cylinder(5, 34)
        spacer = Sketch().circle(8).circle_hole(5.1).extrude(4)
        for name, x in (("input", 0), ("output", d)):
            a.add_instance(name + "_shaft", shaft, (x, 0, 4))
            for z in (8, 22):
                a.add_instance(f"{name}_spacer_{z}", spacer, (x, 0, z))
    return a
