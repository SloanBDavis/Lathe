from cad.dsl import Assembly, Param, Params, Part, feature


class PARAMS(Params):
    axial_offset = Param(0.0, -50, 50)


def build(params: PARAMS) -> Assembly:
    assembly = Assembly()
    with feature("radial engine"):
        for name, part in Part.import_step("fixture.step").items():
            assembly.add_instance(name, part, (0, 0, params.axial_offset))
    return assembly
