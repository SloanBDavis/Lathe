from cad.dsl import Params, Part, Z


class PARAMS(Params):
    pass


def build(params: PARAMS) -> Part:
    part = Part.cylinder(18, 25)
    for radius, z, h in [
        (45, 25, 12),
        (22, 37, 28),
        (15, 65, 15),
        (13, 80, 5),
        (15, 85, 25),
    ]:
        part = part.union(Part.cylinder(radius, h).translate(0, 0, z))
    part = part.chamfer(part.edges().circular().top(), 1)
    part = part.chamfer(part.edges().circular().bottom(), 1)
    part = part.cut(Part.cylinder(7, 112).translate(0, 0, -1))
    for i in range(6):
        part = part.cut(Part.cylinder(3.5, 14).translate(35, 0, 24).rotate(Z, 60 * i))
    return part
