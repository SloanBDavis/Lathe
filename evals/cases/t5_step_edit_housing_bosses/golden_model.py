from cad.dsl import Params, Part, Plane


class PARAMS(Params):
    pass


def build(params: PARAMS) -> Part:
    part = Part.import_step("fixture.step")["stock"]
    z = round(part.bbox().min_pt[2], 4)
    for x in (25, 75):
        part = part.union(Part.cylinder(9, 10, Plane.xz()).translate(x, 0, z + 25))
    roots = (
        part.edges()
        .circular()
        .filter(
            lambda e: abs(e.centroid[1]) < 0.001 and abs(e.centroid[2] - z - 25) < 0.001
        )
    )
    part = part.fillet(roots, 2)
    for x in (25, 75):
        part = part.cut(Part.cylinder(2.75, 22, Plane.xz(11)).translate(x, 0, z + 25))
        part = part.cut(Part.cylinder(5, 6.5, Plane.xz(-4.5)).translate(x, 0, z + 25))
    return part.cut(Part.box(90, 60, 4).translate(5, 5, z + 47))
