from cad.dsl import Assembly, Param, Params, Part, feature


class PARAMS(Params):
    jaw_opening = Param(45.0, 0, 85)


def rod(radius, length, x, y=0, z=34):
    return Part.cylinder(radius, length).rotate((0, 1, 0), 90).translate(x, y, z)


def build(params: PARAMS) -> Assembly:
    a = Assembly()
    gap = params.jaw_opening
    with feature("slide"):
        fixed = Part.box(22, 80, 60).translate(-22, -40, 0)
        slide = Part.box(20, 80, 52).translate(gap, -40, 8)
        for i, y in enumerate((-26, 26)):
            rail = rod(6, 115, 0, y, 20)
            a.add(f"rail_{i}", rail)
            slide = slide.cut(rod(6.2, 115, 0, y, 20))
        bore = rod(7.15, 150, -23)
        bed = Part.box(137, 80, 8).translate(-22, -40, 0)
        a.add("fixed", fixed.union(bed).cut(bore))
        a.add("moving", slide.cut(bore))
    with feature("lead screw"):
        screw = rod(7, 145, gap - 115)
        hub = rod(12, 20, gap + 30)
        handle = Part.cylinder(3, 80).rotate((1, 0, 0), 90).translate(gap + 40, 40, 34)
        a.add("screw", screw.union(hub).cut(handle))
        a.add("handle", handle)
        a.add("thrust", rod(10, 10, gap + 20).cut(rod(7, 12, gap + 19)))
    return a
