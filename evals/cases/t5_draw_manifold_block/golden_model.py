from cad.dsl import Params, Part, Plane


class PARAMS(Params):
    pass


def build(params: PARAMS) -> Part:
    part = Part.box(100, 70, 50)
    part = part.chamfer(part.edges(), 2)
    for x in (10, 90):
        for y in (10, 60):
            part = part.cut(Part.cylinder(3.5, 52).translate(x, y, -1))
    for plane, length, shift in [
        (Plane.yz(-1), 100, (0, 35, 25)),
        (Plane.xz(71), 70, (50, 0, 25)),
        (Plane.xy(-1), 50, (50, 35, 0)),
    ]:
        part = part.cut(Part.cylinder(6, length + 2, plane).translate(*shift))
        part = part.cut(
            Part.cylinder(11, 7, plane)
            .translate(*shift)
            .translate(*(v * (length - 5) for v in plane.normal))
        )
    return part
