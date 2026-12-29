from cad.dsl import Param, Params, Part, Sketch, Z, feature


class PARAMS(Params):
    pilot_diameter = Param(22.4, min=20, max=28)
    pitch = Param(31.0, min=30, max=38)


def build(params: PARAMS) -> Part:
    with feature("Rounded plate"):
        plate = Sketch().rect(50, 50).extrude(6)
        plate = plate.fillet(plate.edges().parallel_to(Z), 5)
    with feature("Motor pilot"):
        plate = plate.cut(Part.cylinder(params.pilot_diameter / 2, 6))
    with feature("Motor screws"):
        half = params.pitch / 2
        drill = Part.cylinder(1.75, 6).translate(half, half, 0)
        return plate.cut(*drill.pattern_circular(4))
