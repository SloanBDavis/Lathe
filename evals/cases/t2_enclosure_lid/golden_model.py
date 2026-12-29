from cad.dsl import Param, Params, Part, Plane, Sketch, feature


class PARAMS(Params):
    wall = Param(2.5, min=2, max=4)
    depth = Param(18.0, min=15, max=24)


def build(params: PARAMS) -> Part:
    with feature("Open underside"):
        lid = Sketch().rect(100, 70).extrude(params.depth)
        lid = lid.shell(lid.faces().bottom(), params.wall)
    with feature("Blind screw bosses"):
        for x in (-40, 40):
            for y in (-25, 25):
                post = Sketch().circle(5, (x, y)).circle_hole(1.6, (x, y))
                lid = lid.union(post.extrude(params.depth - params.wall))
    with feature("Transverse ribs"):
        for x in (-18, 18):
            rib = Sketch(Plane.xy(params.depth - params.wall - 6)).rect(
                2, 70 - 2 * params.wall, (x, 0)
            )
            lid = lid.union(rib.extrude(6))
        return lid
