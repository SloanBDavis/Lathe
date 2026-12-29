from cad.dsl import Param, Params, Part, Plane, Sketch, Z, feature


class PARAMS(Params):
    draft = Param(3.0, min=1, max=5, unit="deg")
    height = Param(35.0, min=28, max=40)


def build(params: PARAMS) -> Part:
    with feature("Die pull"):
        body = Sketch().rect(80, 60).extrude(params.height)
        sides = body.faces().filter(lambda f: abs(f.normal_or_axis[2]) < 0.01)
        body = body.draft(sides, Z, params.draft, Plane.xy())
    with feature("Open pocket"):
        body = body.cut(Sketch(Plane.xy(6)).rect(64, 44).extrude(params.height))
    with feature("Mounting lugs"):
        for x in (-46, 46):
            ear = Sketch().circle(11, (x, 0)).circle_hole(3.5, (x, 0))
            body = body.union(ear.extrude(8))
        return body
