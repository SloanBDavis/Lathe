from cad.dsl import Param, Params, Part, Plane, Sketch, Y, feature


class PARAMS(Params):
    pin_diameter = Param(8.0, min=6, max=10)
    gap = Param(22.0, min=14, max=24)


def build(params: PARAMS) -> Part:
    with feature("Foot"):
        foot = Sketch().rect(40, 40).extrude(8)
    with feature("Rounded yoke"):
        ear = Sketch(Plane.xy(8)).rect(16, 8).extrude(16)
        ear = ear.fillet(ear.edges().parallel_to(Y).top(), 5)
        offset = params.gap / 2 + 4
        yoke = foot.union(ear.translate(0, offset, 0), ear.translate(0, -offset, 0))
    with feature("Pin line"):
        return yoke.cut(
            Sketch(Plane.xz(21)).circle(params.pin_diameter / 2, (0, 16)).extrude(42)
        )
