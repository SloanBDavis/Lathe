from math import pi
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t1_t2 import Faces, verify


def specification(f: Faces, pilot_diameter=22.4, pitch=31):
    r = pilot_diameter / 2
    offsets = (-pitch / 2, pitch / 2)
    area = 2500 - 25 * (4 - pi) - pi * (r * r + 4 * 1.75**2)
    return (
        (-25, -25, 0),
        (25, 25, 6),
        6 * area,
        {
            "pilot": f.cylinders(r, 6, [(0, 0, 3)]),
            "mounting_square": f.cylinders(
                1.75, 6, [(x, y, 3) for x in offsets for y in offsets]
            ),
            "corner_rounds": len(f.of_type("cylinder", 5)) == 4,
        },
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    return verify(__file__, model_path, report, kernel_name, specification)
