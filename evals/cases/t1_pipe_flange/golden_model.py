from cad.dsl import Param, Params, Part, feature


class PARAMS(Params):
    bore_diameter = Param(16.0, min=12, max=28)
    bolt_count = Param(6, min=4, max=12, unit="count")


def build(params: PARAMS) -> Part:
    with feature("Raised register"):
        flange = Part.cylinder(40, 8).union(Part.cylinder(18, 6).translate(0, 0, 8))
    with feature("Flow passage"):
        flange = flange.cut(Part.cylinder(params.bore_diameter / 2, 14))
    with feature("Bolt circle"):
        drill = Part.cylinder(3, 8).translate(28, 0, 0)
        return flange.cut(*drill.pattern_circular(params.bolt_count))
