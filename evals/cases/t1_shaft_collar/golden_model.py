from cad.dsl import Param, Params, Part, Plane, Sketch, feature


class PARAMS(Params):
    bore_diameter = Param(20.0, min=16, max=22)
    slot_width = Param(2.0, min=1, max=4)


def build(params: PARAMS) -> Part:
    with feature("Collar blank"):
        ring = Sketch().circle(22).circle_hole(params.bore_diameter / 2).extrude(14)
    with feature("Saw cut"):
        ring = ring.cut(
            Part.box(23, params.slot_width, 14).translate(0, -params.slot_width / 2, 0)
        )
    with feature("Tangential cross drill"):
        drill = Sketch(Plane.xz(23)).circle(2.5, (16, 7)).extrude(46)
        return ring.cut(drill)
