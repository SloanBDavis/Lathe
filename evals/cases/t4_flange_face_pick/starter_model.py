from cad.dsl import Param, Params, Part, feature


class PARAMS(Params):
    thickness = Param(10.0, 8, 20)
    bolt_count = Param(4, 3, 10, unit="holes")


def build(params: PARAMS) -> Part:
    t = params.thickness
    with feature("flange"):
        flange = Part.cylinder(50, t).union(Part.cylinder(24, t + 12))
        flange = flange.cut(Part.cylinder(15, t + 14))
    with feature("bolt pattern"):
        bolt = Part.cylinder(4, t + 2).translate(38, 0, -1)
        return flange.cut(*bolt.pattern_circular(params.bolt_count)).named("flange")
