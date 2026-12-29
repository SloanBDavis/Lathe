from math import pi
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t1_t2 import Faces, verify


def specification(f: Faces, wall=2.5, depth=18):
    h = depth - wall
    span = 70 - 2 * wall
    centers = [(x, y, h / 2) for x in (-40, 40) for y in (-25, 25)]
    volume = (
        7000 * depth
        - (100 - 2 * wall) * span * h
        + 4 * pi * (25 - 1.6**2) * h
        + 24 * span
    )
    return (
        (-50, -35, 0),
        (50, 35, depth),
        volume,
        {
            "bosses": f.cylinders(5, h, centers),
            "pilots": f.cylinders(1.6, h, centers),
            "roof": f.plane((0, 0, depth), 7000),
            "ribs": all(f.plane((x, 0, h - 6), 2 * span) for x in (-18, 18)),
        },
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    return verify(__file__, model_path, report, kernel_name, specification)
