from cad.dsl import Param, Params, Part, feature


class PARAMS(Params):
    depth = Param(3.0, 2, 5)


def build(params: PARAMS) -> Part:
    with feature("stepped shaft"):
        shaft = Part.import_step("fixture.step")["shaft"]
    with feature("keyway"):
        cutter = Part.box(8, params.depth + 1, 50).translate(-4, 15 - params.depth, 15)
        return shaft.cut(cutter).named("shaft")
