from cad.dsl import Params, Part, Plane, Sketch, Z


class PARAMS(Params):
    pass


def build(params: PARAMS) -> Part:
    part = Part.import_step("fixture.step")["stock"]
    z = round(part.bbox().min_pt[2], 4)
    ends = part.edges().circular().filter(lambda e: abs(e.bbox.max_pt[0] - 15) < 0.001)
    part = part.chamfer(ends, 1.5)
    rib = (
        Sketch(Plane.xz(3))
        .polygon([(24, z + 12), (44, z + 12), (24, z + 32)])
        .extrude(6)
    )
    for i in range(4):
        part = part.union(rib.rotate(Z, i * 90))
    part = part.union(Part.cylinder(8, 16, Plane.yz(22)).translate(0, 0, z + 42))
    return part.cut(Part.cylinder(2.5, 40, Plane.yz()).translate(0, 0, z + 42))
