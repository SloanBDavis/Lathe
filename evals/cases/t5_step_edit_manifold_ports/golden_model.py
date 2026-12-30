from cad.dsl import Params, Part, Plane


class PARAMS(Params):
    pass


def build(params: PARAMS) -> Part:
    part = Part.import_step("fixture.step")["stock"]
    z = round(part.bbox().min_pt[2], 4)
    part = part.cut(Part.cylinder(5, 102, Plane.yz(-1)).translate(0, 30, z + 26))
    part = part.cut(Part.cylinder(9, 9, Plane.yz(92)).translate(0, 30, z + 26))
    return part.cut(Part.box(8, 62, 5).translate(16, -1, z - 1))
