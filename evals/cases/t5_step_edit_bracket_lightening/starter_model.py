from cad.dsl import Params, Part


class PARAMS(Params):
    pass


def build(params: PARAMS) -> Part:
    part = Part.import_step("fixture.step")["stock"]
    return part
