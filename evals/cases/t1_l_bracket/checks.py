from math import pi
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t1_t2 import Faces, verify


def specification(f: Faces, height=60, hole_diameter=6.6):
    r = hole_diameter / 2
    web_area = 40 * (height - 16) / 2
    volume = (
        80 * 50 * 10 + 8 * 50 * (height - 10) + 6 * web_area - 10 * pi * (36 + r * r)
    )
    return (
        (0, -25, 0),
        (80, 25, height),
        volume,
        {
            "drills": f.cylinders(r, 5, [(62, y, 2.5) for y in (-14, 14)]),
            "counterbores": f.cylinders(6, 5, [(62, y, 7.5) for y in (-14, 14)]),
            "gusset": all(
                f.plane((64 / 3, y, (height + 14) / 3), web_area) for y in (-3, 3)
            ),
        },
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    return verify(__file__, model_path, report, kernel_name, specification)
