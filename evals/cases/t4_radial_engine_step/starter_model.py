from cad.dsl import Assembly, Param, Params, Part, feature


class PARAMS(Params):
    axial_offset = Param(0.0, -50, 50)


def build(params: PARAMS) -> Assembly:
    assembly = Assembly()
    with feature("radial engine"):
        parts = Part.import_step("fixture.step")
        name = next(iter(parts))
        assembly.add(name, parts[name])
    return assembly
