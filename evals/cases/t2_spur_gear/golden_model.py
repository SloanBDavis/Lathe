from math import atan, cos, pi, radians, sin, sqrt, tan

from cad.dsl import Param, Params, Part, Sketch, feature


class PARAMS(Params):
    z = Param(20, min=17, max=32, unit="count")
    module = Param(2.0, min=1.5, max=3)
    face_width = Param(10.0, min=6, max=16)
    bore_diameter = Param(12.0, min=8, max=16)


def polar(radius, angle):
    return radius * cos(angle), radius * sin(angle)


def build(params: PARAMS) -> Part:
    pitch = params.z * params.module / 2
    angle = radians(20)
    base = pitch * cos(angle)
    root = pitch - 1.25 * params.module
    tip = pitch + params.module
    step = 2 * pi / params.z
    # Half tooth thickness at the base circle, measured in radians.
    half = step / 4 + tan(angle) - angle
    limit = sqrt((tip / base) ** 2 - 1)
    with feature("Involute flanks"):
        profile = Sketch().move_to(*polar(root, -half))
        for tooth in range(params.z):
            center = tooth * step
            left, right = [], []
            for i in range(13):
                t = limit * i / 12
                radius = base * sqrt(1 + t * t)
                offset = half - t + atan(t)
                left.append(polar(radius, center - offset))
                right.append(polar(radius, center + offset))
            profile.line_to(*left[0]).spline(left)
            profile.arc_to(polar(tip, center), right[-1]).spline(right[::-1])
            profile.line_to(*polar(root, center + half))
            end = ((tooth + 1) % params.z) * step - half
            profile.arc_to(polar(root, center + step / 2), polar(root, end))
    with feature("Through bore and face width"):
        return profile.circle_hole(params.bore_diameter / 2).extrude(params.face_width)
