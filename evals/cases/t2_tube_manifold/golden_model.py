from math import sqrt

from cad.dsl import Param, Params, Part, Plane, Sketch, feature


class PARAMS(Params):
    bend_radius = Param(40.0, min=30, max=55)
    bore_diameter = Param(20.0, min=16, max=22)


def build(params: PARAMS) -> Part:
    r = params.bend_radius
    bore = params.bore_diameter / 2
    with feature("Quarter bend"):
        path = Sketch(Plane.xz()).move_to(0, 0).line_to(0, 30)
        path.arc_to((r - r / sqrt(2), 30 + r / sqrt(2)), (r, 30 + r)).line_to(
            r + 35, 30 + r
        )
        tube = Part.sweep(Sketch().circle(13), path).cut(
            Part.sweep(Sketch().circle(bore), path)
        )
    with feature("Inlet flange"):
        flange = Sketch(Plane.xy(-6)).circle(28).circle_hole(bore)
        for x in (-20, 20):
            flange.circle_hole(3, (x, 0))
        return tube.union(flange.extrude(6))
