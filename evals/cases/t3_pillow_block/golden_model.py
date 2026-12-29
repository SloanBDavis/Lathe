from cad.dsl import Assembly, Param, Params, Part, Sketch, feature


class PARAMS(Params):
    shaft_radius = Param(10.0, 8, 12)


def axial(radius, length, x):
    return Part.cylinder(radius, length).rotate((0, 1, 0), 90).translate(x, 0, 38)


def build(params: PARAMS) -> Assembly:
    a = Assembly()
    r = params.shaft_radius
    with feature("slotted casting"):
        foot = Sketch().rect(40, 120)
        for y in (-46, 46):
            foot.hole(Sketch().slot(22, 9, (0, y)))
        web = Part.box(32, 56, 30).translate(-16, -28, 8)
        casting = foot.extrude(8).union(web, axial(28, 32, -16))
        a.add("housing", casting.cut(axial(18.2, 36, -18)))
    with feature("journal"):
        a.add("bushing", axial(18, 32, -16).cut(axial(r + 0.15, 34, -17)))
        a.add("shaft", axial(r, 120, -60))
        a.add("collar", axial(16, 9, 17).cut(axial(r, 11, 16)))
    return a
