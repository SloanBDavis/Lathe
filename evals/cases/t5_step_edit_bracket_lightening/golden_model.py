from cad.dsl import Params, Part, Z


class PARAMS(Params):
    pass


def build(params: PARAMS) -> Part:
    part = Part.import_step("fixture.step")["stock"]
    z = round(part.bbox().min_pt[2], 4)
    part = part.chamfer(part.edges().top().filter(lambda e: e.geom_type == "line"), 1.5)
    window = Part.box(32, 44, 26)
    window = window.fillet(window.edges().parallel_to(Z), 6)
    for x in (14, 74):
        part = part.cut(window.translate(x, 18, z - 1))
    for x in (9, 111):
        for y in (9, 71):
            part = part.cut(Part.cylinder(2.25, 26).translate(x, y, z - 1))
    return part
