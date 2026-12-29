from cad.dsl import Param, Params, Part, feature


class PARAMS(Params):
    depth = Param(3.0, 2, 5)


def build(params: PARAMS) -> Part:
    with feature("stepped shaft"):
        shaft = Part.import_step("fixture.step")["shaft"]
    return shaft
