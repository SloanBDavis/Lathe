from math import pi
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t1_t2 import Faces, verify


def specification(f: Faces, gap=22, pin_diameter=8):
    r = pin_diameter / 2
    offset = gap / 2 + 4
    ear_area = 16**2 - 2 * 25 * (1 - pi / 4) - pi * r * r
    return (
        (-20, -20, 0),
        (20, 20, 24),
        40 * 40 * 8 + 16 * ear_area,
        {
            "aligned_pins": f.cylinders(
                r, 8, [(0, -offset, 16), (0, offset, 16)], axis=1
            ),
            "ear_rounds": len(f.of_type("cylinder", 5)) == 4,
            "crowns": all(f.plane((0, y, 24), 48) for y in (-offset, offset)),
        },
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    return verify(__file__, model_path, report, kernel_name, specification)
