from cad.dsl import Param, Params, Part, Plane, Sketch, Z, feature


class PARAMS(Params):
    bore_diameter = Param(12.0, min=10, max=15)
    hub_height = Param(8.0, min=5, max=12)


def build(params: PARAMS) -> Part:
    radius = params.bore_diameter / 2
    height = 10 + params.hub_height
    with feature("Grooved rim and hub"):
        profile = Sketch(Plane.xz()).polygon(
            [
                (radius, 0),
                (20, 0),
                (20, 2),
                (16, 4),
                (16, 6),
                (20, 8),
                (20, 10),
                (12, 10),
                (12, height),
                (radius, height),
            ]
        )
        wheel = Part.revolve(profile, (0, 0, 0), Z)
    with feature("Parallel key seat"):
        return wheel.cut(Part.box(radius + 2, 4, height).translate(0, -2, 0))
