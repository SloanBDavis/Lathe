from cad.dsl import Param, Params, Part, Plane, Sketch, feature


class PARAMS(Params):
    height = Param(60.0, min=52, max=80)
    hole_diameter = Param(6.6, min=6, max=8)


def build(params: PARAMS) -> Part:
    with feature("Angle stock"):
        outline = Sketch(Plane.xz(25)).polygon(
            [(0, 0), (80, 0), (80, 10), (8, 10), (8, params.height), (0, params.height)]
        )
        angle = outline.extrude(50)
    with feature("Central gusset"):
        web = Sketch(Plane.xz(3)).polygon([(8, 10), (48, 10), (8, params.height - 6)])
        angle = angle.union(web.extrude(6))
    with feature("Recessed fasteners"):
        for y in (-14, 14):
            angle = angle.cut(
                Part.cylinder(params.hole_diameter / 2, 10).translate(62, y, 0)
            )
            angle = angle.cut(Part.cylinder(6, 5).translate(62, y, 5))
        return angle
