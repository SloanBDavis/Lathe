from cad.dsl import Params, Part, Plane, Sketch


class PARAMS(Params):
    pass


def build(params: PARAMS) -> Part:
    part = Part.box(140, 64, 12).translate(-70, -32, 0)
    part = part.chamfer(part.edges().top(), 2)
    part = part.union(Part.box(64, 36, 32).translate(-32, -18, 12))
    part = part.union(Part.cylinder(32, 36, Plane.xz(18)).translate(0, 0, 44))
    for s in (-1, 1):
        rib = Sketch(Plane.xz(4)).polygon([(32 * s, 12), (50 * s, 12), (32 * s, 38)])
        part = part.union(rib.extrude(8))
        for y in (-20, 20):
            part = part.cut(Part.cylinder(4.5, 14).translate(55 * s, y, -1))
    part = part.cut(Part.cylinder(15, 40, Plane.xz(20)).translate(0, 0, 44))
    return part.cut(Part.cylinder(22, 15, Plane.xz(-4)).translate(0, 0, 44))
