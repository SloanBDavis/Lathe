from cad.dsl import Param, Params, Part, Plane, Sketch, feature


class PARAMS(Params):
    length = Param(90.0, min=70, max=130)
    outlet_diameter = Param(60.0, min=50, max=70)


def build(params: PARAMS) -> Part:
    radius = params.outlet_diameter / 2
    outlet = Plane.xy(params.length)
    with feature("Transition skins"):
        outer = Part.loft([Sketch().rect(84, 84), Sketch(outlet).circle(radius + 2)])
        inner = Part.loft([Sketch().rect(80, 80), Sketch(outlet).circle(radius)])
        duct = outer.cut(inner)
    with feature("Square inlet"):
        base = Sketch(Plane.xy(-5)).rect(104, 104).rect_hole(80, 80)
        duct = duct.union(base.extrude(5))
    with feature("Round outlet"):
        ring = Sketch(outlet).circle(radius + 12).circle_hole(radius)
        return duct.union(ring.extrude(5))
