from cad.dsl import Params, Part, Plane, Sketch, Y


class PARAMS(Params):
    pass


def build(params: PARAMS) -> Part:
    part = Part.box(90, 60, 10).translate(0, -30, 0)
    part = part.union(Part.box(10, 60, 70).translate(0, -30, 10))
    corners = (
        part.edges()
        .parallel_to(Y)
        .filter(
            lambda e: (
                (round(e.centroid[0]), round(e.centroid[2])) in [(10, 10), (0, 80)]
            )
        )
    )
    part = part.fillet(corners, 3)
    web = Sketch(Plane.xz(3)).polygon([(10, 10), (55, 10), (10, 48)]).extrude(6)
    part = part.union(web)
    for y in (-18, 18):
        part = part.cut(Part.cylinder(3.3, 12).translate(72, y, -1))
        part = part.cut(Part.cylinder(6, 6).translate(72, y, 5))
    part = part.cut(Part.box(12, 10, 12).translate(-1, -5, 57))
    for z in (57, 69):
        part = part.cut(Part.cylinder(5, 12, Plane.yz(-1)).translate(0, 0, z))
    return part
