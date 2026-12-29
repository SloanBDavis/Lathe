from math import atan2, degrees, hypot, remainder
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t3_t4 import bodies, close, cylinders, faces, grade


def mesh(report, overrides, output_teeth):
    parts = bodies(report)
    n = overrides.get("input_teeth", 20)
    m = overrides.get("output_teeth", output_teeth)
    module = overrides.get("module", 2)
    angle = overrides.get("input_angle_deg", 0)
    distance = module * (n + m) / 2
    if not close(report.params_values["module"], module):
        return False
    for plate in ("upper", "lower"):
        centers = sorted(p[0] for p in cylinders(parts[plate], 5.2))
        if (
            len(centers) != 2
            or not close(centers[0], 0)
            or not close(centers[1], distance)
        ):
            return False
    for name, x, teeth, phase in (
        ("input", 0, n, angle),
        ("output", distance, m, 180 + 180 / m - angle * n / m),
    ):
        if not close(parts[name + "_shaft"].center_of_mass[0], x):
            return False
        # Count tooth lands and measure their angular phase modulo one tooth.
        tips = []
        for face in faces(report, name):
            u, v, _z = face.centroid
            if abs(hypot(u - x, v) - module * (teeth / 2 + 1)) < 0.05:
                tips.append(degrees(atan2(v, u - x)))
        if len(tips) != teeth or any(
            abs(remainder(t - phase, 360 / teeth)) > 0.01 for t in tips
        ):
            return False
    return len(cylinders(parts["base"], 2)) == 4


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    return grade(
        __file__,
        model_path,
        report,
        kernel_name,
        starter_model_path,
        count=13,
        bbox=(-28, -48, 0, 108, 48, 38),
        volume=135707.91,
        features=lambda r, p: mesh(r, p, 40),
    )
